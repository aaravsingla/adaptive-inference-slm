"""Token counting, stop reason, truncation and seeding (spec section 5)."""
import pytest
import torch

from src.inference.generate import (DecodingSettings, derive_seed, generate_one, generate_pool_for_question,
                                    get_eos_token_ids, greedy_settings, sampled_settings, stop_reason_for)
from src.models.mock_model import EOS_A, EOS_B, MockModel, MockTokenizer, load_mock_model
from src.utils.logging import load_config

QWEN_IM_END, QWEN_ENDOFTEXT = 151645, 151643


class RecordingModel(MockModel):
    """Mock that records the exact generated ids it returns."""

    def generate(self, input_ids, **kw):
        out = super().generate(input_ids, **kw)
        self.last_generated = out[0, input_ids.shape[1]:].tolist()
        return out


def _msgs(q="What is 2 + 3?"):
    return [{"role": "system", "content": "s"}, {"role": "user", "content": f"Problem: {q}"}]


def test_stop_reason_both_qwen_eos_ids():
    eos = [QWEN_IM_END, QWEN_ENDOFTEXT]
    assert stop_reason_for([5, 6, QWEN_IM_END], eos, 96) == "eos"
    assert stop_reason_for([5, 6, QWEN_ENDOFTEXT], eos, 96) == "eos"
    assert stop_reason_for(list(range(10, 106)), eos, 96) == "length"
    with pytest.raises(RuntimeError):
        stop_reason_for([5, 6], eos, 96)


def test_eos_ids_include_generation_config_and_tokenizer():
    model, tok = load_mock_model()
    assert get_eos_token_ids(model, tok) == sorted({EOS_A, EOS_B})


def test_token_count_equals_generated_ids():
    tok = MockTokenizer()
    model = RecordingModel()
    eos = get_eos_token_ids(model, tok)
    for seed in range(20):
        res = generate_one(model, tok, _msgs(), sampled_settings({"max_new_tokens": 96, "temperature": 0.7,
                                                                  "top_p": 0.9}), seed, eos)
        assert res["completion_tokens"] == len(model.last_generated)
        assert res["text"] == tok.decode(model.last_generated)


def test_truncation_recorded_as_length():
    tok = MockTokenizer()
    model = RecordingModel(force_long=True)
    eos = get_eos_token_ids(model, tok)
    settings = DecodingSettings(do_sample=False, max_new_tokens=16)
    res = generate_one(model, tok, _msgs(), settings, None, eos)
    assert res["stop_reason"] == "length"
    assert res["completion_tokens"] == 16 == len(model.last_generated)


def test_truncated_output_is_invalid_in_log():
    cfg = load_config()
    cfg["generation"]["max_new_tokens"] = 16
    model, tok = load_mock_model(force_long=True)
    rows = generate_pool_for_question(model, tok, "q1", "What is 2 + 3?", cfg, [0, 1], 7,
                                      get_eos_token_ids(model, tok), "mock")
    assert all(r["stop_reason"] == "length" and r["is_valid"] is False for r in rows)


def test_normal_output_stops_with_eos():
    model, tok = load_mock_model()
    res = generate_one(model, tok, _msgs(), greedy_settings({"max_new_tokens": 96}), None,
                       get_eos_token_ids(model, tok))
    assert res["stop_reason"] == "eos" and res["completion_tokens"] < 96


def test_seed_derivation_deterministic_and_distinct():
    assert derive_seed(1234, "q0001", 1) == derive_seed(1234, "q0001", 1)
    seeds = {derive_seed(1234, f"q{i:04d}", j) for i in range(50) for j in range(1, 5)}
    assert len(seeds) == 200
    assert derive_seed(1234, "q0001", 1) != derive_seed(1235, "q0001", 1)


def test_sample_pool_reproducible_with_same_seeds():
    cfg = load_config()
    a_model, tok = load_mock_model()
    b_model, _ = load_mock_model()
    eos = get_eos_token_ids(a_model, tok)
    a = generate_pool_for_question(a_model, tok, "q7", "What is 9 * 9?", cfg, [0, 1, 2, 3, 4], 1234, eos, "mock")
    torch.manual_seed(999)  # unrelated global RNG state must not matter
    b = generate_pool_for_question(b_model, tok, "q7", "What is 9 * 9?", cfg, [0, 1, 2, 3, 4], 1234, eos, "mock")
    strip = lambda rows: [{k: v for k, v in r.items() if k != "latency_ms"} for r in rows]
    assert strip(a) == strip(b)
    assert a[0]["seed"] is None and all(r["seed"] is not None for r in a[1:])


def test_decoding_kwargs_override_model_defaults():
    g = greedy_settings({"max_new_tokens": 96}).to_generate_kwargs()
    assert g["do_sample"] is False and g["repetition_penalty"] == 1.0 and g["top_k"] == 0
    s = sampled_settings({"max_new_tokens": 96, "temperature": 0.7, "top_p": 0.9}).to_generate_kwargs()
    assert s == {"do_sample": True, "max_new_tokens": 96, "top_k": 0, "repetition_penalty": 1.0,
                 "temperature": 0.7, "top_p": 0.9}


def test_effective_transformers_config_matches_spec():
    """Replay Transformers' own merge of our kwargs with Qwen's shipped
    generation_config (top_k=20, top_p=0.8, repetition_penalty=1.1) and check
    the settings that generation would actually use. No weights needed."""
    from types import SimpleNamespace

    from transformers import GenerationConfig
    from transformers.generation.utils import GenerationMixin

    qwen = GenerationConfig(do_sample=True, temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.1,
                            eos_token_id=[QWEN_IM_END, QWEN_ENDOFTEXT], pad_token_id=QWEN_ENDOFTEXT)
    fake_model = SimpleNamespace(generation_config=qwen,
                                 config=SimpleNamespace(_get_generation_parameters=lambda: {}))
    merge = lambda kw: GenerationMixin._prepare_generation_config(fake_model, None, **kw)[0]

    g = merge(greedy_settings({"max_new_tokens": 96}).to_generate_kwargs())
    assert g.get_generation_mode().name == "GREEDY_SEARCH"
    assert g.repetition_penalty == 1.0 and g.max_new_tokens == 96

    s = merge(sampled_settings({"max_new_tokens": 96, "temperature": 0.7, "top_p": 0.9}).to_generate_kwargs())
    assert s.get_generation_mode().name == "SAMPLE"
    assert (s.temperature, s.top_p, s.top_k, s.repetition_penalty, s.max_new_tokens) == (0.7, 0.9, 0, 1.0, 96)

    # Sanity check of the test itself: without our overrides, Qwen's defaults would leak in.
    leaked = merge({"do_sample": False, "max_new_tokens": 96})
    assert leaked.repetition_penalty == 1.1


def test_resume_tolerates_partial_last_line(tmp_path):
    from src.utils.logging import read_jsonl_tolerant
    p = tmp_path / "g.jsonl"
    p.write_text('{"a": 1}\n{"a": 2}\n{"a": 3, "b"', encoding="utf-8")
    rows, dropped = read_jsonl_tolerant(p)
    assert rows == [{"a": 1}, {"a": 2}] and dropped
    p.write_text('{"a": 1}\n{"a": \n{"a": 3}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        read_jsonl_tolerant(p)


def test_smoke_test_cannot_write_to_real_result_dirs():
    from scripts.run_experiment import main
    from src.utils.logging import PROJECT_ROOT
    for split in ("validation", "test"):
        with pytest.raises(ValueError):
            main(["--smoke-test", "--split", split, "--max-eval-samples", "1",
                  "--output-dir", str(PROJECT_ROOT / "outputs" / split)])


def test_mock_outputs_rejected_in_real_dirs_and_mixed_models():
    from src.evaluation.run_evaluation import check_models
    from src.utils.logging import PROJECT_ROOT
    with pytest.raises(RuntimeError):
        check_models(PROJECT_ROOT / "outputs" / "test", [{"model": "mock"}])
    with pytest.raises(RuntimeError):
        check_models(PROJECT_ROOT / "outputs" / "smoke", [{"model": "mock"}, {"model": "Qwen/x"}])
    assert check_models(PROJECT_ROOT / "outputs" / "smoke", [{"model": "mock"}]) == ["mock"]


def test_resume_refuses_changed_seed(tmp_path):
    from scripts.run_experiment import main
    out = str(tmp_path / "run")
    main(["--smoke-test", "--max-eval-samples", "2", "--output-dir", out])
    with pytest.raises(RuntimeError):
        main(["--smoke-test", "--max-eval-samples", "3", "--output-dir", out, "--resume", "--seed", "99"])
    main(["--smoke-test", "--max-eval-samples", "3", "--output-dir", out, "--resume"])  # same settings: fine


def test_relative_config_path_is_accepted(tmp_path, monkeypatch):
    """Regression: a relative --config path crashed when run_info.json was written."""
    from scripts.run_experiment import main
    from src.utils.logging import PROJECT_ROOT, read_json
    monkeypatch.chdir(PROJECT_ROOT)
    out = tmp_path / "run"
    main(["--smoke-test", "--max-eval-samples", "2", "--config", "configs/default.yaml", "--output-dir", str(out)])
    assert read_json(out / "run_info.json")["config_file"].replace("\\", "/") == "configs/default.yaml"

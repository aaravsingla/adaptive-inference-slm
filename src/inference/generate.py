"""Generation: prompting, seeding, token counting and stop reason (spec section 5).

Works with the real Hugging Face model and with the mock model, which
implements the same minimal interface (`generate`, `device`,
`generation_config`, and a tokenizer with `apply_chat_template`/`decode`).
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import asdict, dataclass
from typing import Iterable, Optional

import torch

from src.evaluation.answer_parser import parse_final_answer

GREEDY_INDEX = 0


@dataclass(frozen=True)
class DecodingSettings:
    do_sample: bool
    max_new_tokens: int
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    # Explicitly neutralise the extra defaults in Qwen's generation_config.json
    # (top_k=20, repetition_penalty=1.1). Otherwise Transformers would fill
    # them in and the decoding would not match the specification.
    top_k: int = 0
    repetition_penalty: float = 1.0

    def to_generate_kwargs(self) -> dict:
        kw = {"do_sample": self.do_sample, "max_new_tokens": self.max_new_tokens,
              "top_k": self.top_k, "repetition_penalty": self.repetition_penalty}
        if self.do_sample:
            kw["temperature"] = self.temperature
            kw["top_p"] = self.top_p
        else:
            # Neutral values so that no sampling warper is configured for greedy.
            kw["temperature"] = 1.0
            kw["top_p"] = 1.0
        return kw


def greedy_settings(gen_cfg: dict) -> DecodingSettings:
    return DecodingSettings(do_sample=False, max_new_tokens=int(gen_cfg["max_new_tokens"]))


def sampled_settings(gen_cfg: dict) -> DecodingSettings:
    return DecodingSettings(do_sample=True, max_new_tokens=int(gen_cfg["max_new_tokens"]),
                            temperature=float(gen_cfg["temperature"]), top_p=float(gen_cfg["top_p"]))


def derive_seed(base_seed: int, question_id: str, sample_index: int) -> int:
    """Deterministic per-output seed from (base_seed, question_id, sample_index)."""
    key = f"{base_seed}|{question_id}|{sample_index}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "big") & 0x7FFFFFFF


def build_messages(question: str, prompt_cfg: dict) -> list[dict]:
    return [
        {"role": "system", "content": prompt_cfg["system"]},
        {"role": "user", "content": prompt_cfg["user_template"].format(question=question)},
    ]


def get_eos_token_ids(model, tokenizer) -> list[int]:
    """Every EOS id from the model's generation config plus the tokenizer's EOS."""
    ids: set[int] = set()
    eos = getattr(model.generation_config, "eos_token_id", None)
    if isinstance(eos, int):
        ids.add(eos)
    elif eos is not None:
        ids.update(int(e) for e in eos)
    if getattr(tokenizer, "eos_token_id", None) is not None:
        ids.add(int(tokenizer.eos_token_id))
    if not ids:
        raise ValueError("No EOS token ids found")
    return sorted(ids)


def stop_reason_for(gen_ids: list[int], eos_ids: Iterable[int], max_new_tokens: int) -> str:
    """'eos' if generation ended with an EOS token, 'length' if it hit max_new_tokens without one."""
    eos_set = set(eos_ids)
    if gen_ids and gen_ids[-1] in eos_set:
        return "eos"
    if len(gen_ids) >= max_new_tokens:
        return "length"
    raise RuntimeError(f"Generation stopped after {len(gen_ids)} tokens without EOS or length limit")


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.inference_mode()
def generate_one(model, tokenizer, messages: list[dict], settings: DecodingSettings,
                 seed: Optional[int], eos_ids: list[int]) -> dict:
    """Run one generation (batch size 1). Returns text, token ids, counts, stop reason, latency."""
    input_ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                              return_tensors="pt", return_dict=True)["input_ids"]
    input_ids = input_ids.to(model.device)
    attention_mask = torch.ones_like(input_ids)
    if seed is not None:
        _set_seed(seed)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_ids[0]
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model.generate(input_ids=input_ids, attention_mask=attention_mask,
                         eos_token_id=eos_ids, pad_token_id=pad_id,
                         output_hidden_states=False, output_attentions=False,
                         **settings.to_generate_kwargs())
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - t0) * 1000.0
    sequences = out.sequences if hasattr(out, "sequences") else out
    gen_ids = sequences[0, input_ids.shape[1]:].tolist()
    stop_reason = stop_reason_for(gen_ids, eos_ids, settings.max_new_tokens)
    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    return {
        "text": text,
        "completion_tokens": len(gen_ids),  # actual generated ids, including the final EOS token
        "prompt_tokens": int(input_ids.shape[1]),
        "stop_reason": stop_reason,
        "latency_ms": latency_ms,
    }


def generate_pool_for_question(model, tokenizer, question_id: str, question: str, cfg: dict,
                               sample_indices: list[int], base_seed: int, eos_ids: list[int],
                               model_name: str) -> list[dict]:
    """Generate the shared sample pool rows for one question (no labels involved)."""
    gen_cfg = cfg["generation"]
    messages = build_messages(question, cfg["prompt"])
    rows = []
    for idx in sample_indices:
        if idx == GREEDY_INDEX:
            settings, seed = greedy_settings(gen_cfg), None
        else:
            settings, seed = sampled_settings(gen_cfg), derive_seed(base_seed, question_id, idx)
        res = generate_one(model, tokenizer, messages, settings, seed, eos_ids)
        parsed = parse_final_answer(res["text"])
        rows.append({
            "question_id": question_id,
            "sample_index": idx,
            "seed": seed,
            "decoding": asdict(settings),
            "model": model_name,
            "raw_output": res["text"],
            "completion_tokens": res["completion_tokens"],
            "prompt_tokens": res["prompt_tokens"],
            "stop_reason": res["stop_reason"],
            "latency_ms": round(res["latency_ms"], 3),
            "parsed_answer": parsed,
            # Truncated outputs are not valid answers (spec: they count as incorrect).
            "is_valid": parsed is not None and res["stop_reason"] == "eos",
        })
    return rows

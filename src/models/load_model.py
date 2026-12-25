"""Load the real model once (FP16 on GPU) and record load time and memory."""
from __future__ import annotations

import time

import torch


def load_real_model(cfg: dict):
    """Return (model, tokenizer, info). Raises a clear error if loading fails."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name = cfg["model"]["name"]
    if cfg["model"].get("device", "cuda") == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; the real experiment requires the GPU.")
    dtype = getattr(torch, cfg["model"].get("dtype", "float16"))
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    try:
        tokenizer = AutoTokenizer.from_pretrained(name)
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    except Exception as exc:  # report download/load failures clearly; never fall back to the mock
        raise RuntimeError(f"Failed to load model {name!r}: {exc}") from exc
    model = model.to(cfg["model"].get("device", "cuda")).eval()
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    info = {
        "model_name": name,
        "dtype": str(dtype),
        "device": torch.cuda.get_device_name(0),
        "load_time_s": round(load_s, 3),
        "gpu_mem_after_load_mb": round(torch.cuda.memory_allocated() / 2**20, 1),
        "generation_config_eos_token_id": model.generation_config.eos_token_id,
    }
    return model, tokenizer, info

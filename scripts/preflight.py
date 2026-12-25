"""Record the environment and check that the GPU works (Phase 1 gate).

Writes outputs/environment.json. Exits with code 1 if CUDA is unavailable.
"""
from __future__ import annotations

import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.logging import write_json  # noqa: E402


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as exc:  # report, do not crash
        return f"unavailable: {exc}"


def main() -> int:
    import torch

    env = {
        "os": platform.platform(),
        "processor": platform.processor(),
        "cpu_name": _run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"])
        if platform.system() == "Windows" else platform.processor(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "nvidia_smi": _run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                            "--format=csv,noheader"]),
    }
    try:
        import psutil
        env["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
    except ImportError:
        env["ram_gb"] = None
    du = shutil.disk_usage(ROOT)
    env["disk_free_gb"] = round(du.free / 2**30, 1)
    for mod in ("transformers", "numpy", "pandas", "matplotlib", "yaml", "pytest"):
        try:
            env[f"{mod}_version"] = __import__(mod).__version__
        except Exception:
            env[f"{mod}_version"] = None

    ok = torch.cuda.is_available()
    if ok:
        x = torch.randn(512, 512, device="cuda")
        val = float((x @ x).sum().item())
        torch.cuda.synchronize()
        env["gpu_name"] = torch.cuda.get_device_name(0)
        env["gpu_total_mem_mb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**20)
        env["gpu_tensor_op_ok"] = val == val  # finite check (NaN != NaN)
        ok = env["gpu_tensor_op_ok"]
    write_json(ROOT / "outputs" / "environment.json", env)
    for k, v in env.items():
        print(f"{k}: {v}")
    print("PREFLIGHT", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

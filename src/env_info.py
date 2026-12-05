"""Write a compact hardware/software summary to tables/environment.json.

Run from the project root:  python -m src.env_info
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from importlib import metadata

from src.config import SEED, TABLES

PACKAGES = [
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "matplotlib",
    "threadpoolctl",
    "joblib",
    "ipykernel",
]


def _sysctl(key: str) -> str | None:
    """Read a macOS sysctl value; returns None on other platforms."""
    try:
        out = subprocess.run(
            ["sysctl", "-n", key], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _linux_cpu_name() -> str | None:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def _ram_bytes() -> int | None:
    mem = _sysctl("hw.memsize")
    if mem:
        return int(mem)
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return None


def _platform_label() -> str:
    if os.environ.get("COLAB_RELEASE_TAG") or os.path.isdir("/content"):
        return "Google Colab"
    return "local machine"


def _version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def collect() -> dict:
    mem_bytes = _ram_bytes()
    return {
        "seed": SEED,
        "platform": _platform_label(),
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "cpu": _sysctl("machdep.cpu.brand_string") or _linux_cpu_name() or platform.processor(),
        "cpu_cores": os.cpu_count(),
        "ram_gb": round(int(mem_bytes) / 1024**3, 1) if mem_bytes else None,
        "gpu_used": False,
        "python": sys.version.split()[0],
        "packages": {name: _version(name) for name in PACKAGES},
    }


if __name__ == "__main__":
    info = collect()
    out_path = TABLES / "environment.json"
    out_path.write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))
    print(f"\nSaved to {out_path}")

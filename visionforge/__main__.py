"""Print VisionForge's identity, for a shell prompt, a log header or a start-up banner.

Usage:
    venv\\Scripts\\python.exe -m visionforge
    venv\\Scripts\\python.exe -m visionforge --ckpt
"""
from __future__ import annotations

import sys


def main() -> int:
    from .config import LICENCES, best_checkpoint, describe

    print(describe())
    ck = best_checkpoint()
    print(f"  checkpoint    {ck if ck else 'NONE FOUND'}")
    print("  licences")
    for k, v in LICENCES.items():
        print(f"    {k:<12}{v}")
    if "--ckpt" in sys.argv:
        if ck is None:
            print("\nno checkpoint found")
            return 1
        print(f"\nresolved: {ck}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
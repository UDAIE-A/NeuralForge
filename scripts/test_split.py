"""How many photos yield a replaceable top AND a replaceable bottom, per parser.

    venv\\Scripts\\python.exe scripts\\test_split.py

`--parts upper` / `--parts lower` can only repaint a garment the parser found, so a photo where
the skirt's majority label swallowed the crop top is a photo with no replaceable top. This is
the number the whole detection stack is judged on.

The first version of this harness encoded "a dress yields neither pass", which is nonsense: a
dress is labelled `dress`, and `dress` is in BOTH the upper and the lower label sets because a
dress legitimately is both halves of an outfit. That mistake scored a perfectly healthy pipeline
0 of 12. The expectations here are about the split, not about which pass happens to match:

  two stacked garments   both passes must find cloth - the top was not swallowed
  one-piece garment      at least one pass must find cloth - nothing was lost

Slow: one segmenter run per photo per parser. Needs the train set.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / "venv" / "Scripts" / "python.exe"
SC = ROOT / "scripts" / "change_clothes.py"
TRAIN = Path(r"C:\Users\udayk\Videos\AnyDesk\train")
OUT = Path(r"C:\Users\udayk\AppData\Local\Temp\opencode\splitcheck")

# photo, what is worn, two separate pieces?
CASES = [
    ("0008", "backless tube top + skirt", True),
    ("0009", "halter dress", False),
    ("0010", "long dress", False),
    ("0015", "one-shoulder top + skirt", True),
    ("0021", "backless crop top + skirt", True),
    ("0026", "crop top + skirt", True),
    ("0033", "backless crop top + long skirt", True),
    ("0037", "halter dress", False),
    ("0041", "backless dress", False),
    ("0077", "one-piece swimsuit", False),
    ("0099", "one-piece swimsuit", False),
    ("0104", "cut-out dress", False),
]

PARSERS = [("segformer", []), ("sapiens", ["--parser", "sapiens"])]


def run(photo: str, extra: list[str], tag: str) -> str:
    """'y'/'n' per pass, upper then lower."""
    out = OUT / f"{photo}_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    p = subprocess.run([str(PY), str(SC), str(TRAIN / f"{photo}.jpg"), "--upper", "a top",
                        "--lower", "a long skirt", "--mask-only", "--out", str(out), *extra],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    got = ""
    for part in ("upper", "lower"):
        hit = any(f"pass '{part}'" in ln and "mask covers" in ln for ln in (p.stdout or "").splitlines())
        got += "y" if hit else "n"
    return got


def main() -> int:
    if not TRAIN.is_dir():
        sys.exit(f"train set not found at {TRAIN}")
    results: dict[tuple[str, str], str] = {}
    jobs = [(f"photo_{n}", tag, ex) for n, _, _ in CASES for tag, ex in PARSERS]
    for i, (photo, tag, extra) in enumerate(jobs, 1):
        results[(photo, tag)] = run(photo, extra, tag)
        print(f"[{i}/{len(jobs)}] {photo} {tag:9s} -> {results[(photo, tag)]}", flush=True)

    print()
    print(f'{"photo":12s} {"wearing":30s} {"want":6s} {"segformer":10s} {"sapiens":9s}')
    score = {t: 0 for t, _ in PARSERS}
    fails = []
    for num, wearing, two in CASES:
        photo = f"photo_{num}"
        want = "both" if two else "any"
        for tag, _ in PARSERS:
            got = results[(photo, tag)]
            ok = (got == "yy") if two else ("y" in got)
            score[tag] += ok
            if not ok:
                fails.append(f"{photo} ({wearing}) with {tag}: {got}, wanted {want}")
        print(f'{photo:12s} {wearing:30s} {want:6s} {results[(photo, "segformer")]:10s} '
              f'{results[(photo, "sapiens")]:9s}')
    print()
    for tag, _ in PARSERS:
        print(f"{tag}: {score[tag]}/{len(CASES)}")
    print(f"FAILURES: {len(fails)}")
    for f in fails:
        print("  -", f)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
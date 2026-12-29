"""Replay the paper's cached inputs without weights, credentials or network access."""

import argparse
import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from paired_kv import allocate, pack_labels, unpack_labels

ROOT = Path(__file__).resolve().parent
EXP = ROOT / "experiments"
MODELS = {
    "mini": "Qwen2.5-1.5B",
    "q25": "Qwen2.5-7B",
    "ll": "Llama 3-8B",
    "q38": "Qwen3-8B",
    "mis": "Mistral-7B",
}


def replay(tag):
    """Compare every channel assignment to a stored GPU calibration run."""
    costs, expected = [], []
    identifiers = set()
    with (EXP / "measure38" / f"{tag}_layout.csv").open(
        encoding="utf-8-sig", newline=""
    ) as source:
        for row in csv.DictReader(source):
            if row["rule"] != "Mass":
                continue
            head = (int(row["layer"]), int(row["head"]))
            if int(row["channel"]) != len(costs) % 128:
                raise ValueError(f"Unexpected channel order in {tag}")
            if len(costs) % 128 == 0:
                if head in identifiers:
                    raise ValueError(f"Duplicate head in {tag}")
                identifiers.add(head)
                current_head = head
            if head != current_head:
                raise ValueError(f"Incomplete head in {tag}")
            costs.append([float(row[k]) for k in ("one", "two", "three")])
            expected.append(int(row["bits"]))

    widths = allocate(np.asarray(costs).reshape(-1, 128, 3))
    np.testing.assert_array_equal(widths.ravel(), expected)
    np.testing.assert_array_equal(widths.sum(axis=1), 256)
    # Exercise all possible label values for the first head on a 64-token block.
    bits = widths[0]
    labels = np.arange(64, dtype=np.uint8)[None, :] % (1 << bits[:, None])
    packed = pack_labels(labels, bits)
    np.testing.assert_array_equal(unpack_labels(packed, bits), labels)
    print(f"{MODELS[tag]:<16} {len(widths):>3} heads   {widths.size:>6,} matching "
          f"channels   {np.sum(widths == 3):>5,} donor/receiver pairs")
    return widths.size


def run(folder, *args):
    env = dict(os.environ, PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    subprocess.run([sys.executable, *args], cwd=folder, env=env, check=True)


def figures():
    """Regenerate plot inputs from the verified summaries in a scratch directory."""
    if not (EXP / "generated43" / "curves43.csv").is_file():
        raise SystemExit("Run python reproduce.py --full before rebuilding the figures.")
    source = ROOT / "figures"
    build = ROOT / "build" / "figures"
    build.mkdir(parents=True, exist_ok=True)
    for script in ("coordinates.py", "main_panels.py"):
        run(source, script, str(EXP), str(build))
    for tex in source.glob("*.tex"):
        dest = build / tex.name
        if dest.exists() and dest.read_bytes() != tex.read_bytes():
            raise ValueError(f"Unexpected TeX differences in {tex.name}")
        shutil.copyfile(tex, dest)
    for i in range(1, 10):
        with (build / f"fig{i}.stdout").open("wb") as output:
            subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"fig{i}.tex"],
                cwd=build, stdout=output, stderr=subprocess.STDOUT, check=True,
            )
    print("Wrote build/figures/fig1.pdf through fig9.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=[*MODELS, "all"], default="mini")
    parser.add_argument("--full", action="store_true", help="verify all experiment stages")
    parser.add_argument("--figures", action="store_true", help="compile all plots with pdfLaTeX")
    args = parser.parse_args()
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE", "0") not in {"", "0"}:
        parser.error("Run without Python optimization so the archived assertions execute.")
    tags = MODELS if args.model == "all" or args.full else [args.model]
    total = sum(replay(tag) for tag in tags)
    print(f"Verified {total:,} assignments. Each head uses 256 key label bits per token.",
          flush=True)
    if args.full:
        run(EXP, "verify.py")
        run(EXP, "revision/audit49.py")
    if args.figures:
        figures()


if __name__ == "__main__":
    main()

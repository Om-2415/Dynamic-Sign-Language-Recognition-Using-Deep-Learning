"""Merge two keypoint datasets into one split CSV + one keypoint root (via symlinks).

Used in Phase 4 to train on WLASL-100 + ASL Citizen together:

    python scripts/make_combined_csv.py \
        --part wlasl=splits/wlasl100.csv=data/kp_wlasl100 \
        --part aslc=splits/aslcitizen98.csv=data/kp_aslcitizen \
        --test-from aslc --out splits/combined98.csv --kp-root data/kp_combined

Each part's clip paths get a prefix (wlasl/..., aslc/...) and data/kp_combined/<prefix> is a
symlink to that part's keypoint folder, so no files are copied. Train and val rows of every part
are kept. Only the --test-from part keeps split=test; the others' test rows become test_<prefix>,
which evaluate.py can still score with --split test_<prefix>.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slr.splits import read_split  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--part", action="append", required=True, help="prefix=split.csv=keypoint_root")
    p.add_argument("--test-from", required=True, help="prefix whose test rows stay the test split")
    p.add_argument("--out", required=True)
    p.add_argument("--kp-root", required=True)
    a = p.parse_args(argv)

    kp_root = Path(a.kp_root)
    kp_root.mkdir(parents=True, exist_ok=True)
    frames = []
    for spec in a.part:
        try:
            prefix, csv, root = spec.split("=")
        except ValueError:
            sys.exit(f"--part must look like prefix=split.csv=keypoint_root, got {spec!r}")
        df = read_split(csv)
        df["path"] = prefix + "/" + df["path"].astype(str)
        if prefix != a.test_from:
            df.loc[df.split == "test", "split"] = f"test_{prefix}"
        df["source"] = prefix
        frames.append(df)
        link = kp_root / prefix
        target = os.path.relpath(Path(root).resolve(), kp_root.resolve())
        if link.is_symlink() or link.exists():
            if not link.is_symlink() or os.readlink(link) != target:
                sys.exit(f"{link} exists and is not a link to {root}; remove it first.")
        else:
            os.symlink(target, link, target_is_directory=True)
        print(f"{prefix}: {len(df)} clips from {csv}; {link} -> {target}")

    out = pd.concat(frames, ignore_index=True)
    if a.test_from not in set(out.source):
        sys.exit(f"--test-from {a.test_from!r} is not one of the parts")
    cols = [c for c in ["path", "label", "signer", "split", "video", "source"] if c in out.columns]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out[cols].to_csv(a.out, index=False)
    print(out.groupby(["split", "source"]).size().to_string())
    print(f"classes: {out.label.nunique()}  ->  wrote {a.out}")


if __name__ == "__main__":
    main()

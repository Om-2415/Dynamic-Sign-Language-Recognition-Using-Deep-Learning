"""Turn the ASL Citizen download into a split CSV this project can use.

ASL Citizen (Microsoft, 2023): 83k self-recorded webcam videos, 2,731 signs, 52 signers,
official signer-independent train / val / test splits.

Put the download here (only these are needed; user.txt is the licence/readme):
    data/asl_citizen/splits/train.csv  val.csv  test.csv
    data/asl_citizen/videos/*.mp4

Cross-dataset test (WLASL-100 model -> ASL Citizen clips of the same words):
    python scripts/make_aslcitizen_csv.py --vocab splits/wlasl100.csv --splits test --out splits/aslcitizen_wlasl100.csv

The output has the columns path, label, signer, split, video, so it works directly with
extract_keypoints.py and evaluate.py. Labels are renamed to the WLASL spelling (e.g. BOOK -> book).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd


def find_col(df: pd.DataFrame, *keys: str) -> str:
    for c in df.columns:
        low = c.lower()
        if any(k in low for k in keys):
            return c
    sys.exit(f"Could not find a column like {keys} in {list(df.columns)}")


def base(g: str) -> str:
    """'DRINK_2' / 'drink 2' / 'Drink(2)' -> 'drink'."""
    s = re.sub(r"[^a-z0-9]+", " ", str(g).lower()).strip()
    s = re.sub(r"(\s*\d+)+$", "", s).strip()
    return s.replace(" ", "_")


def safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(s))


def load(root: Path, splits: list[str]) -> pd.DataFrame:
    parts = []
    for s in splits:
        f = root / "splits" / f"{s}.csv"
        if not f.exists():
            sys.exit(f"Missing {f}")
        d = pd.read_csv(f, dtype=str, keep_default_na=False)
        vid, gloss = find_col(d, "video", "file"), find_col(d, "gloss", "label", "sign")
        who = find_col(d, "participant", "user", "signer")
        parts.append(pd.DataFrame({"video": d[vid].str.strip(), "gloss": d[gloss].str.strip(),
                                   "signer": "asl_" + d[who].str.strip(), "split": s}))
    return pd.concat(parts, ignore_index=True)


def match_vocab(df: pd.DataFrame, vocab: list[str]) -> tuple[pd.DataFrame, dict, list]:
    """Map ASL Citizen glosses onto vocab words. Exact match wins; otherwise numbered
    variants (HOT_1, HOT_2) are all accepted and reported."""
    glosses = sorted(df.gloss.unique())
    exact = {g.lower(): g for g in glosses}
    by_base: dict[str, list[str]] = {}
    for g in glosses:
        by_base.setdefault(base(g), []).append(g)
    mapping, missing = {}, []
    for w in vocab:
        if w.lower() in exact:
            mapping[exact[w.lower()]] = w
        elif base(w) in by_base:
            for g in by_base[base(w)]:
                mapping[g] = w
        else:
            missing.append(w)
    out = df[df.gloss.isin(mapping)].copy()
    out["label"] = out.gloss.map(mapping)
    return out, mapping, missing


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="data/asl_citizen")
    p.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    p.add_argument("--vocab", default=None, help="split CSV whose labels to keep (e.g. splits/wlasl100.csv)")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    root = Path(a.root)
    df = load(root, a.splits)
    print(f"ASL Citizen rows: {len(df)} ({df.gloss.nunique()} glosses, {df.signer.nunique()} signers)")

    if a.vocab:
        vocab = sorted(pd.read_csv(a.vocab, dtype=str, keep_default_na=False)["label"].unique())
        df, mapping, missing = match_vocab(df, vocab)
        variants = {w: [g for g, v in mapping.items() if v == w] for w in set(mapping.values())}
        multi = {w: gs for w, gs in variants.items() if len(gs) > 1}
        print(f"Words matched: {len(variants)}/{len(vocab)}")
        if multi:
            print("Words matched to several ASL Citizen variants (all kept):",
                  "; ".join(f"{w}={'/'.join(gs)}" for w, gs in sorted(multi.items())))
        if missing:
            print(f"Not in ASL Citizen ({len(missing)}): {', '.join(missing)}")
    else:
        df["label"] = df.gloss

    exists = df.video.map(lambda v: (root / "videos" / v).exists())
    if (~exists).any():
        print(f"!! {int((~exists).sum())} listed videos not found in {root/'videos'} - skipped")
        df = df[exists]
    if df.empty:
        sys.exit("No usable videos. Check --root points at the ASL_Citizen folder.")

    df["path"] = df.video.map(lambda v: safe(Path(v).stem))
    if df.path.duplicated().any():
        sys.exit("Duplicate clip names after cleaning.")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df[["path", "label", "signer", "split", "video"]].to_csv(out, index=False)
    for s in a.splits:
        d = df[df.split == s]
        print(f"{s:5s}: {len(d):6d} clips, {d.label.nunique()} words, {d.signer.nunique()} signers")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

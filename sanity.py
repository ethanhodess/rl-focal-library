#!/usr/bin/env python3
import argparse
import json
import pickle
from pathlib import Path

import numpy as np

# Approximate MMLU accuracies (%) from Table 1 of the paper, matched by substring
# on the lowercase folder name. Some may differ slightly (test split, Qwen version).
REF = [("phi-2", 55.82), ("gemma-2b", 40.26), ("gemma-7b", 63.87),
       ("llama-2-7b", 41.79), ("mistral-7b", 59.67), ("llama-2-13b", 53.40),
       ("llama-2-70b", 68.53), ("mixtral-8x7b", 70.42), ("mixtral-8x22b", 76.36),
       ("llama-3-70b", 77.29), ("deepseek", 71.24), ("qwen", 82.68)]

PROB_KEYS = ("prediction", "probs", "prob", "proba", "probabilities", "pred_probs", "logits",
             "outputs", "preds", "predictions", "y_pred", "pred")
LABEL_KEYS = ("label", "labels", "target", "targets", "gold", "answer",
              "answers", "y", "y_true", "truth")
SUBJ_KEYS = ("subject", "subjects", "task", "category")


def load_any(p: Path):
    s = p.suffix.lower()
    if s == ".npy":
        return np.load(p, allow_pickle=True)
    if s == ".npz":
        return dict(np.load(p, allow_pickle=True))
    if s in (".csv", ".tsv"):
        import pandas as pd
        return pd.read_csv(p, sep="\t" if s == ".tsv" else ",")
    if s in (".pt", ".pth"):
        import torch
        return torch.load(p, map_location="cpu")
    if s == ".json":
        with open(p) as f:
            return json.load(f)
    # .pkl / unknown extension: try pickle, then numpy, then json
    for loader in (lambda: pickle.load(open(p, "rb")),
                   lambda: np.load(p, allow_pickle=True),
                   lambda: json.load(open(p))):
        try:
            return loader()
        except Exception:
            continue
    raise ValueError(f"Could not read {p}")


def describe(obj, name="root", depth=0, maxdepth=3):
    pad = "  " * depth
    if hasattr(obj, "columns"):
        print(f"{pad}{name}: DataFrame shape={obj.shape} columns={list(obj.columns)}")
    elif isinstance(obj, dict):
        print(f"{pad}{name}: dict[{len(obj)}] keys={list(obj)[:15]}")
        if depth < maxdepth:
            for k, v in list(obj.items())[:8]:
                describe(v, str(k), depth + 1, maxdepth)
    elif isinstance(obj, (list, tuple)):
        print(f"{pad}{name}: {type(obj).__name__}[{len(obj)}]")
        if obj and depth < maxdepth:
            describe(obj[0], "[0]", depth + 1, maxdepth)
    elif hasattr(obj, "shape"):
        print(f"{pad}{name}: {type(obj).__name__} shape={tuple(obj.shape)} "
              f"dtype={getattr(obj, 'dtype', '?')}")
    else:
        print(f"{pad}{name}: {type(obj).__name__} = {str(obj)[:60]}")


def to_columns(obj):
    if hasattr(obj, "columns"):
        return {c: obj[c].to_numpy() for c in obj.columns}
    if isinstance(obj, dict):
        return obj
    if isinstance(obj, list) and obj and isinstance(obj[0], dict):
        return {k: [r[k] for r in obj] for k in obj[0]}
    raise ValueError("Unrecognized structure; run --inspect, then use --prob-key/--label-key")


def pick(cols, candidates, override=None):
    if override:
        return cols[override]
    low = {str(k).lower(): k for k in cols}
    for c in candidates:
        if c in low:
            return cols[low[c]]
    return None


def parse_vec(r):
    """Handles real arrays and CSV cells like '[0.1, 0.2, 0.3, 0.4]' or 'tensor([...])'."""
    if isinstance(r, str):
        s = r.replace("tensor(", " ").replace("array(", " ")
        for ch in "[](),":
            s = s.replace(ch, " ")
        return np.array(s.split(), dtype=float)
    return np.asarray(r, dtype=float).ravel()


def as_probs(x):
    vecs = [parse_vec(r) for r in x]
    if len({len(v) for v in vecs}) != 1 or len(vecs[0]) < 2:
        raise ValueError(f"'prediction' does not look like a probability vector; "
                         f"first cell parsed as {vecs[0]}. Run --inspect and check the column.")
    return np.stack(vecs)


def as_labels(x):
    x = np.asarray(x)
    if x.ndim == 2:  # one-hot
        return x.argmax(1)
    if x.dtype.kind in "USO":  # letters like "A"
        letters = {c: i for i, c in enumerate("ABCDEFGHIJ")}
        return np.array([letters.get(str(v).strip().upper(),
                                     int(v) if str(v).strip().isdigit() else -1) for v in x])
    return x.astype(int)


def model_files(path: Path):
    if path.is_file():
        return [path]
    return sorted(f for f in path.rglob("*") if f.is_file() and not f.name.startswith("."))


def load_model(path: Path, args):
    P, L, S = [], [], []
    for f in model_files(path):
        cols = to_columns(load_any(f))
        p = pick(cols, PROB_KEYS, args.prob_key)
        l = pick(cols, LABEL_KEYS, args.label_key)
        if p is None or l is None:
            raise ValueError(f"{f}: prob/label keys not found among {list(cols)[:20]}")
        s = pick(cols, SUBJ_KEYS)
        p = as_probs(p)
        P.append(p)
        L.append(as_labels(l))
        S += list(s) if s is not None else [f.stem] * len(p)
    return np.concatenate(P), np.concatenate(L), np.array(S)


def focal_diversity(C):
    """C: bool correctness matrix [questions, models]. Implements Eq. 6 of the paper."""
    M = C.shape[1]
    js = np.arange(M + 1)
    scores = []
    for i in range(M):
        sub = ~C[~C[:, i]]  # failure indicators on questions where model i fails
        if len(sub) == 0:
            continue
        pj = np.bincount(sub.sum(1), minlength=M + 1) / len(sub)
        pk1 = (js / M * pj).sum()
        pk2 = (js * (js - 1) / (M * (M - 1)) * pj).sum()
        scores.append(1 - pk2 / pk1)
    return float(np.mean(scores))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/marl-focal-base-model-outputs/mmlu_hf")
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--prob-key")
    ap.add_argument("--label-key")
    args = ap.parse_args()

    root = Path(args.root)
    models = sorted(d for d in root.iterdir() if not d.name.startswith("."))
    print(f"Found {len(models)} model entries in {root}:")
    for m in models:
        print("  ", m.name)

    if args.inspect:
        first = models[0]
        files = model_files(first)
        print(f"\n{first.name}: {len(files)} file(s), e.g. {[f.name for f in files[:5]]}")
        describe(load_any(files[0]), files[0].name)
        return

    data = {}
    for m in models:
        data[m.name] = load_model(m, args)

    # --- per-model accuracy vs paper ---
    print(f"\n{'model':32s} {'N':>7s} {'acc%':>7s} {'paper%':>7s} {'diff':>6s} {'rowsum':>7s}")
    for name, (P, L, S) in data.items():
        acc = 100 * (P.argmax(1) == L).mean()
        ref = next((r for k, r in REF if k in name.lower()), None)
        diff = f"{acc - ref:+.1f}" if ref else "-"
        print(f"{name:32s} {len(L):7d} {acc:7.2f} {str(ref or '-'):>7s} {diff:>6s} "
              f"{P.sum(1).mean():7.3f}")

    # --- alignment checks across models ---
    names = list(data)
    L0, S0 = data[names[0]][1], data[names[0]][2]
    same_n = all(len(data[n][1]) == len(L0) for n in names)
    same_l = same_n and all((data[n][1] == L0).all() for n in names)
    same_s = same_n and all((data[n][2] == S0).all() for n in names)
    print(f"\nSame #questions across models: {same_n}")
    print(f"Same labels in same order:     {same_l}")
    print(f"Same subject tags/order:       {same_s}")
    print(f"Subjects/groups found: {len(set(S0))} (min/max per group: "
          f"{min(np.unique(S0, return_counts=True)[1])}/{max(np.unique(S0, return_counts=True)[1])})")
    if not same_l:
        print("WARNING: models are not aligned; ensemble numbers below are not valid.")
        return

    # --- ensemble checks ---
    probs = np.stack([data[n][0] for n in names], axis=1)  # [N, M, C]
    preds = probs.argmax(2)
    correct = preds == L0[:, None]
    votes = np.apply_along_axis(lambda r: np.bincount(r, minlength=probs.shape[2]), 1, preds)
    plurality = (votes + 1e-3 * probs.mean(1)).argmax(1)
    print("\nEnsemble results (all models):")
    print(f"  best single model acc : {100 * correct.mean(0).max():.2f}")
    print(f"  plurality vote acc    : {100 * (plurality == L0).mean():.2f}")
    print(f"  mean-probability acc  : {100 * (probs.mean(1).argmax(1) == L0).mean():.2f}")
    print(f"  oracle (any correct)  : {100 * correct.any(1).mean():.2f}")
    print(f"  focal diversity       : {focal_diversity(correct):.3f}")
    print("\nIf per-model accuracies are close to the paper column and the oracle is far above "
          "the best single model, the data is usable.")


if __name__ == "__main__":
    main()
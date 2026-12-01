#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from sanity import as_labels, parse_vec

LETTERS = "ABCD"


def fmt_q(ex, with_answer):
    s = ex["question"].strip() + "\n" + "\n".join(
        f"{l}. {c}" for l, c in zip(LETTERS, ex["choices"])) + "\nAnswer:"
    return s + (" " + LETTERS[ex["answer"]] if with_answer else "")


def build_prompt(subject, dev, ex, k):
    head = f"The following are multiple choice questions (with answers) about {subject.replace('_', ' ')}.\n\n"
    shots = "\n\n".join(fmt_q(d, True) for d in dev[:k])
    return head + (shots + "\n\n" if k else "") + fmt_q(ex, False)


def letter_token_ids(tok):
    base = tok("Answer:", add_special_tokens=False).input_ids
    ids = []
    for l in LETTERS:
        full = tok("Answer: " + l, add_special_tokens=False).input_ids
        if full[:len(base)] != base:
            print(f"  warning: tokenization of 'Answer: {l}' does not extend 'Answer:'")
        ids.append(full[-1])
    print("Letter token ids:", ids, [tok.decode([i]) for i in ids])
    return ids


@torch.no_grad()
def score(model, tok, subject, dev, ex, k, special, letter_ids, max_len):
    kk = k
    while True:
        ids = tok(build_prompt(subject, dev, ex, kk), add_special_tokens=special,
                  return_tensors="pt").input_ids
        if ids.shape[1] <= max_len or kk == 0:  # drop shots until it fits, like the harness
            break
        kk -= 1
    ids = ids[:, -max_len:].to(model.device)
    logits = model(ids).logits[0, -1].float()
    return torch.log_softmax(logits, -1)[letter_ids].cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-id", default="microsoft/phi-2")
    ap.add_argument("--stored-name", default="phi-2", help="folder name under --root")
    ap.add_argument("--root", default="data/marl-focal-base-model-outputs/mmlu_hf")
    ap.add_argument("--subjects", nargs="+", default=["abstract_algebra", "anatomy", "philosophy"])
    ap.add_argument("--max-q", type=int, default=100, help="questions per subject")
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.hf_id)
    model = AutoModelForCausalLM.from_pretrained(
        args.hf_id, torch_dtype=getattr(torch, args.dtype), device_map="auto").eval()
    max_len = min(getattr(model.config, "max_position_embeddings", 2048), 4096)
    letter_ids = letter_token_ids(tok)

    variants = [("5-shot, no BOS", 5, False), ("5-shot, + BOS", 5, True), ("0-shot, no BOS", 0, False)]
    store = {v[0]: {"ours": [], "stored": [], "label": [], "gold": []} for v in variants}
    qmatch, lmatch, total = 0, 0, 0

    for subj in args.subjects:
        ds = load_dataset("cais/mmlu", subj)
        dev, test = list(ds["dev"]), list(ds["test"])
        st = pd.read_csv(Path(args.root) / args.stored_name / f"{subj}.csv")
        n = min(args.max_q, len(test), len(st))
        stored = np.stack([parse_vec(x) for x in st["prediction"][:n]])
        slabel = as_labels(st["label"][:n])
        # alignment: does the dataset's question text appear in the stored question field?
        for i in range(n):
            total += 1
            qmatch += test[i]["question"].strip() in str(st["question"].iloc[i])
            lmatch += test[i]["answer"] == slabel[i]
        for name, k, special in variants:
            Q = np.stack([score(model, tok, subj, dev, test[i], k, special, letter_ids, max_len)
                          for i in range(n)])
            d = store[name]
            d["ours"].append(Q)
            d["stored"].append(stored)
            d["gold"].append(np.array([t["answer"] for t in test[:n]]))
        print(f"done {subj} ({n} questions)")

    print(f"\nAlignment with cais/mmlu test order: question text found in stored field "
          f"{100 * qmatch / total:.1f}%, label equal {100 * lmatch / total:.1f}%")
    print(f"\n{'variant':18s} {'acc ours':>9s} {'acc stored':>11s} {'argmax agree':>13s} "
          f"{'mean |diff|':>12s}")
    for name, _, _ in variants:
        d = store[name]
        Q, P, g = np.concatenate(d["ours"]), np.concatenate(d["stored"]), np.concatenate(d["gold"])
        print(f"{name:18s} {100 * (Q.argmax(1) == g).mean():9.1f} {100 * (P.argmax(1) == g).mean():11.1f} "
              f"{100 * (Q.argmax(1) == P.argmax(1)).mean():12.1f}% {np.abs(Q - P).mean():12.3f}")


if __name__ == "__main__":
    main()
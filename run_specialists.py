#!/usr/bin/env python3
import argparse
import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import get_dataset_config_names, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from calibrate import build_prompt, fmt_q, letter_token_ids

MODELS = {
    # math
    "qwen25_math_7b": "Qwen/Qwen2.5-Math-7B",
    # law
    "saul_7b": "Equall/Saul-7B-Base",
    # medical
    "biomistral_7b": "BioMistral/BioMistral-7B",
    # finance
    "adaptllm_finance": "AdaptLLM/finance-LLM",
}

# Target-domain subjects first so partial runs are still useful.
PRIORITY = [
    "abstract_algebra", "college_mathematics", "elementary_mathematics", "high_school_mathematics",
    "high_school_statistics", "professional_law", "jurisprudence", "international_law",
    "anatomy", "clinical_knowledge", "college_biology", "college_medicine", "medical_genetics",
    "nutrition", "professional_medicine", "virology", "human_aging", "high_school_biology",
    "econometrics", "high_school_macroeconomics", "high_school_microeconomics",
    "professional_accounting", "college_computer_science", "computer_security",
    "high_school_computer_science", "machine_learning", "electrical_engineering",
    "astronomy", "college_chemistry", "college_physics", "conceptual_physics",
    "high_school_chemistry", "high_school_physics",
]

LOG = None


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    if LOG:
        with open(LOG, "a") as f:
            f.write(line + "\n")


def prepare(subject, dev, test, tok, k, special, max_len):
    items = []
    for ex in test:
        kk = k
        while True:  # drop shots until the prompt fits, like the harness does
            ids = tok(build_prompt(subject, dev, ex, kk), add_special_tokens=special).input_ids
            if len(ids) <= max_len or kk == 0:
                break
            kk -= 1
        items.append(ids[-max_len:])
    return items


@torch.no_grad()
def forward_last(model, seqs, pad_id, letter_ids):
    """Right-padded batch; read logits at each sequence's last real token."""
    dev = next(model.parameters()).device
    L = max(len(s) for s in seqs)
    inp = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for r, s in enumerate(seqs):
        inp[r, :len(s)] = torch.tensor(s)
        att[r, :len(s)] = 1
    logits = model(input_ids=inp.to(dev), attention_mask=att.to(dev)).logits
    rows = torch.arange(len(seqs), device=logits.device)
    last = torch.tensor([len(s) - 1 for s in seqs], device=logits.device)
    sel = logits[rows, last].float()
    return torch.log_softmax(sel, -1)[:, letter_ids].cpu().numpy()


def run_subject(model, items, pad_id, letter_ids, bs):
    order = sorted(range(len(items)), key=lambda j: len(items[j]))  # length-sorted batches
    out = np.zeros((len(items), 4), dtype=np.float32)
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        seqs = [items[j] for j in idx]
        try:
            out[idx] = forward_last(model, seqs, pad_id, letter_ids)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            for j in idx:  # fall back to one at a time
                out[j] = forward_last(model, [items[j]], pad_id, letter_ids)[0]
    return out


def main():
    global LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["all"], help=f"names from {list(MODELS)} or 'all'")
    ap.add_argument("--out", default="specialist_outputs")
    ap.add_argument("--subjects", nargs="+", default=None)
    ap.add_argument("--shots", type=int, default=5)
    ap.add_argument("--bos", action="store_true", help="add special tokens (BOS); use what calibrate.py chose")
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--max-q-per-subject", type=int, default=0, help="0 = full test set; else first N")
    args = ap.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    LOG = out_root / "run.log"

    all_subj = [s for s in get_dataset_config_names("cais/mmlu") if s not in ("all", "auxiliary_train")]
    subjects = args.subjects or (
        [s for s in PRIORITY if s in all_subj] + [s for s in all_subj if s not in PRIORITY])
    names = list(MODELS) if args.models == ["all"] else args.models
    log(f"models={names} subjects={len(subjects)} shots={args.shots} bos={args.bos} "
        f"dtype={args.dtype} bs={args.bs} cap={args.max_q_per_subject}")

    for name in names:
        todo = [s for s in subjects if not (out_root / name / f"{s}.csv").exists()]
        if not todo:
            log(f"{name}: nothing to do")
            continue
        model = tok = None
        try:
            hf = MODELS[name]
            log(f"{name}: loading {hf}")
            tok = AutoTokenizer.from_pretrained(hf, use_fast=False)
            model = AutoModelForCausalLM.from_pretrained(
                hf, torch_dtype=getattr(torch, args.dtype), device_map="auto").eval()
            max_len = min(getattr(model.config, "max_position_embeddings", 2048), 4096)
            pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
            letter_ids = letter_token_ids(tok)
            (out_root / name).mkdir(exist_ok=True)
            t0 = time.time()
            for subj in todo:
                ds = load_dataset("cais/mmlu", subj)
                dev, test = list(ds["dev"]), list(ds["test"])
                if args.max_q_per_subject:
                    test = test[:args.max_q_per_subject]
                items = prepare(subj, dev, test, tok, args.shots, args.bos, max_len)
                scores = run_subject(model, items, pad_id, letter_ids, args.bs)
                labels = [ex["answer"] for ex in test]
                df = pd.DataFrame({
                    "idx": range(len(test)),
                    "question": [fmt_q(ex, False) for ex in test],
                    "prediction": [str(r.tolist()) for r in scores],
                    "label": labels,
                })
                tmp = out_root / name / f"{subj}.csv.tmp"
                df.to_csv(tmp, index=False)
                tmp.rename(out_root / name / f"{subj}.csv")  # atomic: no half-written files
                acc = 100 * (scores.argmax(1) == np.array(labels)).mean()
                log(f"{name} {subj}: n={len(test)} acc={acc:.1f} ({(time.time() - t0) / 60:.1f} min elapsed)")
        except Exception as e:
            log(f"FAILED {name}: {e!r}")
        finally:
            del model, tok
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
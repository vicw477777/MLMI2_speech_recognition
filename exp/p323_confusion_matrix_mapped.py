#!/usr/bin/env python3
"""
MLMI2 Part 3.2.3 / 3.2.4 - Confusion matrix (CTC greedy + backtrace)

- For 3.2.3 (39 phones): set --vocab vocab_39.txt and (optionally) --axis_vocab vocab_39.txt
- For 3.2.4 (61 phones trained, map to 39 for comparable PER/confusions):
    --vocab vocab_61.txt --axis_vocab vocab_39.txt --phone_map phone_map

Outputs:
  figs/p323_confusion_<tag>.csv
  figs/p323_confusion_<tag>.pdf
  figs/p323_top_confusions_<tag>.txt
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import matplotlib.pyplot as plt

import models
from utils import concat_inputs


# -------------------------
# Helpers
# -------------------------
def load_vocab(vocab_path: str) -> Dict[str, int]:
    vocab = {}
    with open(vocab_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            vocab[line.strip()] = idx
    return vocab


def get_blank_id(vocab: Dict[str, int]) -> int:
    """
    Robust blank id lookup.
    Common choices in this coursework / CTC tooling:
      - "" (empty string)
      - "_" 
      - "<blank>"
      - "<eps>"
    Fallback to 0.
    """
    for k in ("", "_", "<blank>", "<eps>"):
        if k in vocab:
            return vocab[k]
    return 0


def load_phone_map(path: str) -> Dict[str, str]:
    """
    Parse phone_map format like:
        ao: aa
        ax: ah
    Ignores empty lines / comments.
    """
    mp = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if ":" in s:
                a, b = s.split(":", 1)
                mp[a.strip()] = b.strip()
            else:
                parts = s.split()
                if len(parts) >= 2:
                    mp[parts[0]] = parts[1]
    return mp


def normalise_fbank(feat: torch.Tensor) -> torch.Tensor:
    mean = feat.mean(dim=0, keepdim=True)
    std = feat.std(dim=0, keepdim=True).clamp_min(1e-5)
    return (feat - mean) / std


def ctc_greedy_decode(argmax_ids: np.ndarray, blank_id: int) -> List[int]:
    """
    Standard CTC collapse:
      - remove repeats
      - remove blanks
    """
    out = []
    prev = None
    for i in argmax_ids.tolist():
        if prev is None or i != prev:
            if i != blank_id:
                out.append(i)
        prev = i
    return out


def align_with_backtrace(ref: List[str], hyp: List[str]) -> List[Tuple[str, Optional[str], Optional[str]]]:
    """
    Backtrace alignment producing ops:
      ("eq", a, b), ("sub", a, b), ("del", a, None), ("ins", None, b)

    Simple DP edit-distance aligner with backtrace (no external deps).
    """
    n, m = len(ref), len(hyp)
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    bt = np.zeros((n + 1, m + 1), dtype=np.int8)  # 0 diag, 1 up (del), 2 left (ins)

    for i in range(1, n + 1):
        dp[i, 0] = i
        bt[i, 0] = 1
    for j in range(1, m + 1):
        dp[0, j] = j
        bt[0, j] = 2

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost_sub = 0 if ref[i - 1] == hyp[j - 1] else 1
            cand = [
                (dp[i - 1, j - 1] + cost_sub, 0),  # diag
                (dp[i - 1, j] + 1, 1),             # del
                (dp[i, j - 1] + 1, 2),             # ins
            ]
            best = min(cand, key=lambda x: x[0])
            dp[i, j] = best[0]
            bt[i, j] = best[1]

    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        move = bt[i, j]
        if move == 0:
            a = ref[i - 1]
            b = hyp[j - 1]
            ops.append(("eq" if a == b else "sub", a, b))
            i -= 1
            j -= 1
        elif move == 1:
            ops.append(("del", ref[i - 1], None))
            i -= 1
        else:
            ops.append(("ins", None, hyp[j - 1]))
            j -= 1

    ops.reverse()
    return ops


def top_items(d: dict, k: int):
    return sorted(d.items(), key=lambda x: x[1], reverse=True)[:k]


def save_top_confusions_txt(subs: dict, dels: dict, ins: dict, out_txt: str, k: int = 30):
    Path(out_txt).parent.mkdir(parents=True, exist_ok=True)

    lines = []

    def log(s=""):
        print(s)
        lines.append(s)

    log(f"# Generated: {datetime.now()}")
    log("")

    log("===== TOP SUBSTITUTIONS =====")
    for (a, b), c in top_items(subs, k):
        log(f"{a:>4s} -> {b:<4s} : {c}")

    log("")
    log("===== TOP DELETIONS (ref -> <del>) =====")
    for a, c in top_items(dels, k):
        log(f"{a:>4s} -> <del> : {c}")

    log("")
    log("===== TOP INSERTIONS (<ins> -> hyp) =====")
    for b, c in top_items(ins, k):
        log(f"<ins> -> {b:<4s} : {c}")

    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
        f.write("\n")

    print(f"[saved] {out_txt}")


def is_blank_tok(t: str) -> bool:
    # Safety: aggressively filter blank-like symbols from ref/hyp before alignment
    return t in ("", "_", "<blank>", "<eps>")


# -------------------------
# Main
# -------------------------
def main():
    ap = argparse.ArgumentParser(description="MLMI2 Part 3.2.3/3.2.4 - Confusion matrix (CTC greedy + backtrace).")

    ap.add_argument("--json_path", required=True, help="e.g. json/dev_fbank.json or json/test_fbank.json")
    ap.add_argument("--model_path", required=True, help="path to trained checkpoint (state_dict)")

    # Model vocab (output layer)
    ap.add_argument("--vocab", default="vocab_39.txt", help="vocab used by the MODEL (39 or 61)")

    # Axis vocab (for confusion matrix labels); for 3.2.4 mapping, set to vocab_39.txt
    ap.add_argument("--axis_vocab", default="", help="vocab used by the CONFUSION AXES (default = --vocab)")

    # Optional mapping (61->39)
    ap.add_argument("--phone_map", default="", help="path to phone_map for mapping tokens (optional)")

    # Must match training model
    ap.add_argument("--num_layers", type=int, required=True)
    ap.add_argument("--fbank_dims", type=int, default=23)
    ap.add_argument("--model_dims", type=int, required=True)
    ap.add_argument("--concat", type=int, default=1)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--bidirectional", type=int, default=1)

    # Practical knobs
    ap.add_argument("--max_utts", type=int, default=0, help="0 = use all utterances (default).")
    ap.add_argument("--tag", default="", help="suffix tag for outputs, e.g. test_best")
    ap.add_argument("--topk", type=int, default=30, help="top-K confusions in txt output")
    ap.add_argument("--fig_dpi", type=int, default=200)
    ap.add_argument("--cmap", default="magma_r", help="matplotlib colormap name, e.g. magma_r")
    ap.add_argument("--log_scale", action="store_true", help="plot log1p(C) for better visibility")

    args = ap.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    model_vocab = load_vocab(args.vocab)
    inv_model_vocab = {i: p for p, i in model_vocab.items()}
    blank_id = get_blank_id(model_vocab)

    axis_vocab_path = args.axis_vocab.strip() or args.vocab
    axis_vocab = load_vocab(axis_vocab_path)
    axis_tokens = list(axis_vocab.keys())
    axis_set = set(axis_tokens)

    phone_map = None
    if args.phone_map.strip():
        phone_map = load_phone_map(args.phone_map.strip())

    meta = json.load(open(args.json_path, "r", encoding="utf-8"))
    utts = list(meta.keys())
    if args.max_utts and args.max_utts > 0:
        utts = utts[: args.max_utts]

    # Build model
    model = models.BiLSTM(
        num_layers=args.num_layers,
        in_dims=args.fbank_dims * args.concat,
        hidden_dims=args.model_dims,
        out_dims=len(model_vocab),
        dropout=args.dropout,
        bidirectional=bool(args.bidirectional),
    ).to(device)

    print("Loading model:", args.model_path)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()

    def map_tok(t: str) -> str:
        if phone_map is None:
            return t
        return phone_map.get(t, t)

    def is_blank_sym(s: str) -> bool:
        return is_blank_tok(s)

    # confusion axes exclude blank symbols by design
    phones = [p for p in axis_tokens if not is_blank_sym(p)]
    phones = ["<blank>" if p == "" else p for p in phones]

    row_syms = phones + ["<ins>"]
    col_syms = phones + ["<del>"]

    row_index = {p: i for i, p in enumerate(row_syms)}
    col_index = {p: j for j, p in enumerate(col_syms)}

    C = np.zeros((len(row_syms), len(col_syms)), dtype=np.int64)

    subs = {}  # (ref, hyp) -> count
    dels = {}  # ref -> count
    ins = {}   # hyp -> count

    def inc(d, k, v=1):
        d[k] = d.get(k, 0) + v

    print(f"Evaluating {len(utts)} utterances from {args.json_path} on {device} ...")
    print(f"Model vocab: {args.vocab} (V={len(model_vocab)}), blank_id={blank_id}")
    print(f"Axis  vocab: {axis_vocab_path} (V={len(axis_vocab)})")
    if phone_map is not None:
        print(f"Phone map: {args.phone_map} (mapping enabled)")

    for n, utt in enumerate(utts, 1):
        fbank_path = meta[utt]["fbank"]
        ref_str = meta[utt]["phn"]

        # ref tokens -> optional map -> filter blanks (safety)
        ref = [map_tok(t) for t in ref_str.split()]
        ref = [t for t in ref if not is_blank_tok(t)]

        feat = torch.load(fbank_path)  # [T, F]
        if feat.dim() != 2:
            raise ValueError(f"{utt}: unexpected fbank shape {tuple(feat.shape)} at {fbank_path}")

        feat = normalise_fbank(feat)
        feat = feat.unsqueeze(1).to(device)  # [T, 1, F]
        in_lens = torch.tensor([feat.shape[0]], dtype=torch.long, device=device)

        feat, in_lens = concat_inputs(feat, in_lens, factor=args.concat)

        with torch.no_grad():
            logits = model(feat).squeeze(1)  # [T, V_model]
            argmax_ids = torch.argmax(logits, dim=-1).cpu().numpy()  # [T]

        hyp_ids = ctc_greedy_decode(argmax_ids, blank_id=blank_id)
        hyp_raw = [inv_model_vocab[i] for i in hyp_ids]
        hyp = [map_tok(t) for t in hyp_raw]
        hyp = [t for t in hyp if not is_blank_tok(t)]  # critical safety

        # Axis vocab coverage checks (post-map, post-filter)
        for t in ref:
            if t not in axis_set:
                raise KeyError(
                    f"Ref token '{t}' not found in axis vocab ({axis_vocab_path}). "
                    f"Check phone_map / json phone set."
                )
        for t in hyp:
            if t not in axis_set:
                raise KeyError(
                    f"Hyp token '{t}' not found in axis vocab ({axis_vocab_path}). "
                    f"Check phone_map / vocab files / blank id."
                )

        ops = align_with_backtrace(ref, hyp)

        for op, a, b in ops:
            if op in ("eq", "sub"):
                # a and b are non-blank phones by construction
                C[row_index[a], col_index[b]] += 1
                if op == "sub":
                    inc(subs, (a, b), 1)
            elif op == "del":
                C[row_index[a], col_index["<del>"]] += 1
                inc(dels, a, 1)
            else:
                C[row_index["<ins>"], col_index[b]] += 1
                inc(ins, b, 1)

        if n % 200 == 0:
            print(f"  processed {n}/{len(utts)}")

    Path("figs").mkdir(parents=True, exist_ok=True)
    tag = args.tag.strip()
    if tag:
        tag = "_" + tag

    out_csv = f"figs/p323_confusion{tag}.csv"
    out_pdf = f"figs/p323_confusion{tag}.pdf"
    out_txt = f"figs/p323_top_confusions{tag}.txt"

    # save csv
    with open(out_csv, "w", encoding="utf-8") as f:
        f.write("," + ",".join(col_syms) + "\n")
        for i, r in enumerate(row_syms):
            f.write(r + "," + ",".join(str(x) for x in C[i].tolist()) + "\n")
    print(f"[saved] {out_csv}")

    # plot pdf
    plot_mat = np.log1p(C) if args.log_scale else C

    plt.figure(figsize=(14, 12))
    plt.imshow(plot_mat, aspect="auto", cmap=args.cmap)
    plt.title(f"Confusion matrix (rows=ref + <ins>, cols=hyp + <del>){tag}")
    plt.xlabel("Hypothesis phoneme (+ <del>)")
    plt.ylabel("Reference phoneme (+ <ins>)")
    plt.xticks(np.arange(len(col_syms)), col_syms, rotation=90, fontsize=7)
    plt.yticks(np.arange(len(row_syms)), row_syms, fontsize=7)
    plt.tight_layout()
    plt.savefig(out_pdf, dpi=args.fig_dpi)
    print(f"[saved] {out_pdf}")

    save_top_confusions_txt(subs=subs, dels=dels, ins=ins, out_txt=out_txt, k=args.topk)

    print("Done.")


if __name__ == "__main__":
    main()

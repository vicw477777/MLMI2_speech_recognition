import argparse
import json
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

import models
from utils import concat_inputs


def load_vocab(vocab_path: str) -> dict:
    vocab = {}
    with open(vocab_path) as f:
        for idx, line in enumerate(f):
            vocab[line.strip()] = idx
    return vocab


def get_blank_id(vocab: dict) -> int:
    if "" in vocab:
        return vocab[""]
    if "_" in vocab:
        return vocab["_"]
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json_path", required=True)
    ap.add_argument("--utt", required=True)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--vocab", default="vocab_39.txt")

    ap.add_argument("--num_layers", type=int, default=2)
    ap.add_argument("--fbank_dims", type=int, default=23)
    ap.add_argument("--model_dims", type=int, default=512)
    ap.add_argument("--concat", type=int, default=1)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--bidirectional", type=int, default=1)

    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=-1)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    vocab = load_vocab(args.vocab)
    inv_vocab = {i: p for p, i in vocab.items()}
    blank_id = get_blank_id(vocab)

    meta = json.load(open(args.json_path))
    feat = torch.load(meta[args.utt]["fbank"])
    mean = feat.mean(dim=0, keepdim=True)
    std = feat.std(dim=0, keepdim=True).clamp_min(1e-5)
    feat = (feat - mean) / std

    feat = feat.unsqueeze(1).to(device)
    in_lens = torch.tensor([feat.shape[0]], dtype=torch.long, device=device)
    feat, in_lens = concat_inputs(feat, in_lens, factor=args.concat)

    model = models.BiLSTM(
        num_layers=args.num_layers,
        in_dims=args.fbank_dims * args.concat,
        hidden_dims=args.model_dims,
        out_dims=len(vocab),
        dropout=args.dropout,
        bidirectional=bool(args.bidirectional),
    ).to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()

    with torch.no_grad():
        logits = model(feat).squeeze(1)
        prob = torch.softmax(logits, dim=-1).cpu().numpy()  # [T,V]

    T = prob.shape[0]
    s = max(0, args.start)
    e = T if args.end < 0 else min(T, args.end)
    prob = prob[s:e]

    # 选出在整段里“峰值最大”的 K 个 phone（排除 blank）
    peak = prob.max(axis=0)  # [V]
    peak[blank_id] = -1.0
    top_ids = np.argsort(-peak)[: args.k]

    Path("figs").mkdir(exist_ok=True)
    out = args.out.strip() or f"figs/p32_topk_tracks_{args.utt}.pdf"

    x = np.arange(s, e)
    plt.figure(figsize=(12, 4))
    # blank 也画出来当对照
    plt.plot(x, prob[:, blank_id], label="P(<blank>)")

    for pid in top_ids:
        name = inv_vocab.get(int(pid), str(pid))
        if name == "":
            name = "<blank>"
        plt.plot(x, prob[:, pid], label=f"P({name})")

    plt.xlabel("Frame index")
    plt.ylabel("Probability")
    plt.title(f"Top-{args.k} posterior tracks: {args.utt}")
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(out)
    print(f"Saved: {out}")
    print("Top IDs:", top_ids.tolist())


if __name__ == "__main__":
    main()

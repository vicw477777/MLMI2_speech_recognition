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


def load_feat(meta, utt):
    feat = torch.load(meta[utt]["fbank"])
    mean = feat.mean(dim=0, keepdim=True)
    std = feat.std(dim=0, keepdim=True).clamp_min(1e-5)
    return (feat - mean) / std


def rle_segments(ids: np.ndarray):
    # run-length encoding segments: (start, end, id)
    segs = []
    if len(ids) == 0:
        return segs
    start = 0
    cur = ids[0]
    for i in range(1, len(ids)):
        if ids[i] != cur:
            segs.append((start, i, int(cur)))
            start = i
            cur = ids[i]
    segs.append((start, len(ids), int(cur)))
    return segs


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

    ap.add_argument("--min_len", type=int, default=2, help="label segments with length >= this")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    vocab = load_vocab(args.vocab)
    inv_vocab = {i: p for p, i in vocab.items()}
    blank_id = get_blank_id(vocab)

    meta = json.load(open(args.json_path))
    if args.utt not in meta:
        raise KeyError(f"{args.utt} not in {args.json_path}")

    feat = load_feat(meta, args.utt).unsqueeze(1).to(device)  # [T,1,F]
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
        logits = model(feat).squeeze(1)  # [T,V]
        prob = torch.softmax(logits, dim=-1).cpu().numpy()
        ids = prob.argmax(axis=1).astype(int)  # [T]

    segs = rle_segments(ids)

    Path("figs").mkdir(exist_ok=True)
    out = args.out.strip() or f"figs/p32_argmax_timeline_{args.utt}.pdf"

    plt.figure(figsize=(14, 2.8))
    # 画一条“时间轴”，段上写 phone
    y0, h = 0.2, 0.6
    for (s, e, pid) in segs:
        if pid == blank_id:
            continue  # 你也可以不跳过 blank，把它画出来更“CTC”
        plt.fill_between([s, e], y0, y0 + h, alpha=0.8)
        if (e - s) >= args.min_len:
            phone = inv_vocab.get(pid, str(pid))
            if phone == "":
                phone = "<blank>"
            plt.text((s + e) / 2, y0 + h + 0.05, phone, ha="center", va="bottom", fontsize=8, rotation=90)

    plt.ylim(0, 1.2)
    plt.xlim(0, len(ids))
    plt.yticks([])
    plt.xlabel("Frame index")
    plt.title(f"Argmax phone segments (non-blank): {args.utt}")

    ref = meta[args.utt].get("phn", "")
    if ref:
        plt.tight_layout(rect=[0, 0.12, 1, 1])
        plt.figtext(0.01, 0.01, f"REF: {ref}", ha="left", fontsize=7)
    else:
        plt.tight_layout()

    plt.savefig(out)
    print(f"Saved: {out}")

    # best-path collapse (CTC style) for quick comparison
    collapsed = []
    prev = None
    for pid in ids:
        if pid != prev:
            if pid != blank_id:
                collapsed.append(inv_vocab.get(int(pid), str(pid)))
        prev = pid
    collapsed = ["<blank>" if p == "" else p for p in collapsed]
    print("PRED (collapsed):", " ".join(collapsed))


if __name__ == "__main__":
    main()

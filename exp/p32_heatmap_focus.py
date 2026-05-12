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

    ap.add_argument("--window", type=int, default=180, help="window length (frames)")
    ap.add_argument("--out", default="")
    ap.add_argument("--cmap", default="magma_r")  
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
        logits = model(feat).squeeze(1)       # [T,V]
        prob = torch.softmax(logits, dim=-1).cpu().numpy()

    T, V = prob.shape
    # 找“非 blank 活跃”的位置：score = 1 - P(blank)
    score = 1.0 - prob[:, blank_id]
    # 用滑窗求和找最活跃窗口
    win = min(args.window, T)
    csum = np.cumsum(np.concatenate([[0.0], score]))
    sums = csum[win:] - csum[:-win]
    start = int(np.argmax(sums))
    end = start + win

    mat = prob[start:end].T  # [V, win]
    phones = [inv_vocab[i] for i in range(V)]
    phones = ["<blank>" if p == "" else p for p in phones]

    Path("figs").mkdir(exist_ok=True)
    out = args.out.strip() or f"figs/p32_heatmap_focus_{args.utt}_{start}-{end}.pdf"

    plt.figure(figsize=(12, 7))
    plt.imshow(mat, aspect="auto", cmap=args.cmap, vmin=0.0, vmax=1.0, interpolation="nearest")
    plt.xlabel(f"Frame index (zoomed)  [{start}..{end})")
    plt.ylabel("Phoneme")
    plt.yticks(np.arange(V), phones)
    plt.title(f"Posterior heatmap (focused): {args.utt}")
    plt.tight_layout()
    plt.savefig(out)
    print(f"Saved: {out}")
    print(f"Focused window: start={start}, end={end}, mean blank={prob[start:end, blank_id].mean():.3f}")


if __name__ == "__main__":
    main()

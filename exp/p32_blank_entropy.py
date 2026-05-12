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


def load_feat_from_json(json_path: str, utt: str) -> torch.Tensor:
    meta = json.load(open(json_path))
    if utt not in meta:
        raise KeyError(f"{utt} not in {json_path}")
    feat = torch.load(meta[utt]["fbank"])  # [T, F]
    if feat.dim() != 2:
        raise ValueError(f"Unexpected feat shape {feat.shape}")
    # per-utt normalization (match your dataloader)
    mean = feat.mean(dim=0, keepdim=True)
    std = feat.std(dim=0, keepdim=True).clamp_min(1e-5)
    return (feat - mean) / std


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

    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=-1)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    vocab = load_vocab(args.vocab)
    blank_id = get_blank_id(vocab)

    feat = load_feat_from_json(args.json_path, args.utt)  # [T,F]
    feat = feat.unsqueeze(1).to(device)  # [T,1,F]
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
        logits = model(feat).squeeze(1)        # [T, V]
        prob = torch.softmax(logits, dim=-1)   # [T, V]
        prob_np = prob.cpu().numpy()

    T = prob_np.shape[0]
    s = max(0, args.start)
    e = T if args.end < 0 else min(T, args.end)

    blank = prob_np[s:e, blank_id]
    # entropy over vocab: -sum p log p
    ent = -(prob_np[s:e] * np.log(prob_np[s:e] + 1e-12)).sum(axis=1)
    maxp = prob_np[s:e].max(axis=1)

    Path("figs").mkdir(exist_ok=True)
    out = args.out.strip() or f"figs/p32_blank_entropy_{args.utt}.pdf"

    x = np.arange(s, e)
    plt.figure(figsize=(12, 4))
    plt.plot(x, blank, label="P(blank)")
    plt.plot(x, maxp, label="max_t P(phone)")
    plt.plot(x, ent / (ent.max() + 1e-12), label="entropy (normed)")  # 同轴更直观
    plt.xlabel("Frame index")
    plt.ylabel("Value")
    plt.title(f"Blank / max prob / entropy: {args.utt}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out)
    print(f"Saved: {out}")
    print(f"blank mean={blank.mean():.3f}, blank max={blank.max():.3f}, entropy mean={ent.mean():.3f}")


if __name__ == "__main__":
    main()

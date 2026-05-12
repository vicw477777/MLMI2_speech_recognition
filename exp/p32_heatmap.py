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
    # Most common in this coursework: blank token is "" (empty string) at id 0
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

    # model hyperparams (must match training)
    ap.add_argument("--num_layers", type=int, default=1)
    ap.add_argument("--fbank_dims", type=int, default=23)
    ap.add_argument("--model_dims", type=int, default=128)
    ap.add_argument("--concat", type=int, default=1)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--bidirectional", type=int, default=1)

    ap.add_argument("--out", default="")
    ap.add_argument("--title", default="")

    # plotting options
    ap.add_argument("--cmap", default="viridis_r", help="use *_r so higher prob looks darker")
    ap.add_argument("--origin", default="upper", choices=["upper", "lower"])
    args = ap.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    vocab = load_vocab(args.vocab)
    inv_vocab = {i: p for p, i in vocab.items()}
    blank_id = get_blank_id(vocab)

    meta = json.load(open(args.json_path))
    if args.utt not in meta:
        raise KeyError(f"utt={args.utt} not found in {args.json_path}")

    fbank_path = meta[args.utt]["fbank"]
    feat = torch.load(fbank_path)  # expected [T, F]
    if feat.dim() != 2:
        raise ValueError(f"Unexpected fbank shape {feat.shape} from {fbank_path}")

    # match your dataloader normalization
    mean = feat.mean(dim=0, keepdim=True)
    std = feat.std(dim=0, keepdim=True).clamp_min(1e-5)
    feat = (feat - mean) / std

    # [T, B=1, F]
    feat = feat.unsqueeze(1).to(device)
    in_lens = torch.tensor([feat.shape[0]], dtype=torch.long, device=device)

    # concat frames exactly as training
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
        logits = model(feat).squeeze(1)       # [T, V]
        prob = torch.softmax(logits, dim=-1)  # [T, V]
        prob = prob.cpu().numpy()

    # plot matrix: [V, T]
    mat = prob.T
    phones = [inv_vocab[i] for i in range(mat.shape[0])]
    phones = ["<blank>" if p == "" else p for p in phones]

    Path("figs").mkdir(parents=True, exist_ok=True)
    out = args.out.strip() or f"figs/p32_heatmap_{args.utt}.pdf"
    title = args.title.strip() or f"Output posterior heatmap: {args.utt}"

    plt.figure(figsize=(12, 8))

    im = plt.imshow(
        mat,
        aspect="auto",
        origin=args.origin,
        cmap= 'magma_r',     # e.g. viridis_r / magma_r / plasma_r / inferno_r
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
    )

    plt.xlabel("Frame index")
    plt.ylabel("Phoneme")
    plt.yticks(np.arange(len(phones)), phones)
    plt.title(title)

    cbar = plt.colorbar(im, fraction=0.02, pad=0.02)
    cbar.set_label("Posterior probability")

    plt.tight_layout()
    plt.savefig(out)
    print(f"Saved heatmap to {out}")

    # quick numeric summary (useful for writing observations)
    blank_series = prob[:, blank_id]
    print(f"blank mean prob = {blank_series.mean():.3f}, max = {blank_series.max():.3f}")


if __name__ == "__main__":
    main()

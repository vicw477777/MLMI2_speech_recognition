import argparse
from datetime import datetime

import numpy as np
import torch

import models
from decoder import decode


def load_vocab(vocab_path: str) -> dict:
    vocab = {}
    with open(vocab_path) as f:
        for idx, line in enumerate(f):
            vocab[line.strip()] = idx
    return vocab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--vocab", default="vocab_39.txt")
    ap.add_argument("--dev_json", default="json/dev_fbank.json")
    ap.add_argument("--test_json", default="json/test_fbank.json")

    # must match training (your best model config)
    ap.add_argument("--num_layers", type=int, default=2)
    ap.add_argument("--fbank_dims", type=int, default=23)
    ap.add_argument("--model_dims", type=int, default=512)
    ap.add_argument("--concat", type=int, default=1)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--bidirectional", type=int, default=1)

    ap.add_argument("--penalties", type=str, default="0,0.05,0.1,0.15,0.2,0.3")
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    vocab = load_vocab(args.vocab)
    args.vocab = vocab
    args.device = device

    model = models.BiLSTM(
        num_layers=args.num_layers,
        in_dims=args.fbank_dims * args.concat,
        hidden_dims=args.model_dims,
        out_dims=len(vocab),
        dropout=args.dropout,
        bidirectional=bool(args.bidirectional),
    ).to(device)

    print("========== 3.2.2 Blank Penalty Sweep ==========")
    print(f"Time: {datetime.now()}")
    print(f"Device: {device}")
    print(f"Model path: {args.model_path}")
    print("===============================================")

    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()

    penalties = [float(x.strip()) for x in args.penalties.split(",") if x.strip() != ""]

    print("| blank_penalty | DEV  SUB | DEV  DEL | DEV  INS | DEV  PER | TEST SUB | TEST DEL | TEST INS | TEST PER |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for p in penalties:
        dev = decode(model, args, args.dev_json, blank_penalty=p)
        test = decode(model, args, args.test_json, blank_penalty=p)
        print(f"| {p:>11.3f} | {dev[0]:>7.2f} | {dev[1]:>7.2f} | {dev[2]:>7.2f} | {dev[4]:>7.2f} |"
              f" {test[0]:>7.2f} | {test[1]:>7.2f} | {test[2]:>7.2f} | {test[4]:>7.2f} |")


if __name__ == "__main__":
    main()

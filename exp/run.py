# run.py
import argparse
import random
from datetime import datetime

import numpy as np
import torch

import models
from trainer import train
from decoder import decode


def load_vocab(vocab_path: str) -> dict:
    vocab = {}
    with open(vocab_path, "r") as f:
        for idx, line in enumerate(f):
            tok = line.rstrip("\n").strip()  # blank line -> ""
            vocab[tok] = idx
    return vocab


def main():
    p = argparse.ArgumentParser(description="Running MLMI2 experiments")

    # Data
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--train_json", type=str, default="json/train_fbank.json")
    p.add_argument("--dev_json", type=str, default="json/dev_fbank.json")
    p.add_argument("--test_json", type=str, default="json/test_fbank.json")

    # Vocab / mapping
    p.add_argument("--vocab", type=str, default="vocab_39.txt")
    p.add_argument("--phone_map", type=str, default="", help="Optional 61->39 phone map file for comparable PER")

    # Model
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_layers", type=int, default=1)
    p.add_argument("--fbank_dims", type=int, default=23)
    p.add_argument("--model_dims", type=int, default=128)
    p.add_argument("--concat", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--bidirectional", type=int, default=1)

    # Training
    p.add_argument("--optim", type=str, default="sgd", choices=["sgd", "adam"])
    p.add_argument("--lr", type=float, default=0.5)
    p.add_argument("--momentum", type=float, default=0.0)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--gradclip", type=float, default=0.0)

    p.add_argument("--halve_on_dev_up", action="store_true")
    p.add_argument("--plateau_scheduler", action="store_true")

    p.add_argument("--report_interval", type=int, default=50)
    p.add_argument("--num_epochs", type=int, default=20)

    args = p.parse_args()

    # Seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    # Device
    args.device = "cuda:0" if torch.cuda.is_available() else "cpu"

    # Vocab
    args.vocab = load_vocab(args.vocab)

    print("========== MLMI2 RUN START ==========")
    print(f"Time: {datetime.now()}")
    print(f"Torch: {torch.__version__}  Device: {args.device}")
    print("Args:", args)
    print("=====================================")

    model = models.BiLSTM(
        num_layers=args.num_layers,
        in_dims=args.fbank_dims * args.concat,
        hidden_dims=args.model_dims,
        out_dims=len(args.vocab),
        dropout=args.dropout,
        bidirectional=bool(args.bidirectional),
    ).to(args.device)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Total number of model parameters is {num_params}")

    start = datetime.now()
    model_path = train(model, args)
    end = datetime.now()

    dur = (end - start).total_seconds()
    print(f"Training finished in {dur/60:.2f} minutes.")
    print(f"Model saved to {model_path}")

    # Load best and evaluate (PER mapping if phone_map is provided)
    print(f"Loading model from {model_path}")
    model.load_state_dict(torch.load(model_path, map_location=args.device))
    model.eval()

    dev_results = decode(model, args, args.dev_json)
    print("DEV  SUB: {:.2f}%, DEL: {:.2f}%, INS: {:.2f}%, COR: {:.2f}%, PER: {:.2f}%".format(*dev_results))

    test_results = decode(model, args, args.test_json)
    print("TEST SUB: {:.2f}%, DEL: {:.2f}%, INS: {:.2f}%, COR: {:.2f}%, PER: {:.2f}%".format(*test_results))


if __name__ == "__main__":
    main()

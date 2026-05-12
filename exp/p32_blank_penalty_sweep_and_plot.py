# p32_blank_penalty_sweep_and_plot.py
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import torch

import models
from decoder import decode


def load_vocab(vocab_path: str) -> dict:
    vocab = {}
    with open(vocab_path) as f:
        for idx, line in enumerate(f):
            vocab[line.strip()] = idx
    return vocab


def parse_penalties(s: str) -> list[float]:
    # "0,0.05,0.1" or "0:1.5:0.05" (start:end:step)
    s = s.strip()
    if ":" in s:
        a, b, step = s.split(":")
        a = float(a); b = float(b); step = float(step)
        out = []
        x = a
        # include b with tolerance
        while x <= b + 1e-12:
            out.append(round(x, 10))
            x += step
        return out
    return [float(x) for x in s.split(",") if x.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--vocab", default="vocab_39.txt")
    ap.add_argument("--dev_json", default="json/dev_fbank.json")
    ap.add_argument("--test_json", default="json/test_fbank.json")

    # must match the saved model architecture
    ap.add_argument("--num_layers", type=int, required=True)
    ap.add_argument("--fbank_dims", type=int, default=23)
    ap.add_argument("--model_dims", type=int, required=True)
    ap.add_argument("--concat", type=int, default=1)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--bidirectional", type=int, default=1)

    ap.add_argument("--penalties", default="0:1.5:0.05")  # extend here
    ap.add_argument("--out_csv", default="figs/p32_blank_penalty_sweep.csv")
    args = ap.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    vocab = load_vocab(args.vocab)

    # build model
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

    # args object for decoder
    class A: pass
    dargs = A()
    dargs.device = device
    dargs.vocab = vocab
    dargs.concat = args.concat

    penalties = parse_penalties(args.penalties)

    Path("figs").mkdir(parents=True, exist_ok=True)

    rows = []
    for p in penalties:
        dev = decode(model, dargs, args.dev_json, blank_penalty=p)
        test = decode(model, dargs, args.test_json, blank_penalty=p)
        row = {
            "blank_penalty": p,
            "dev_sub": dev[0], "dev_del": dev[1], "dev_ins": dev[2], "dev_per": dev[4],
            "test_sub": test[0], "test_del": test[1], "test_ins": test[2], "test_per": test[4],
        }
        rows.append(row)
        print(f"p={p:.3f} | DEV del={dev[1]:.2f} ins={dev[2]:.2f} per={dev[4]:.2f} "
              f"| TEST del={test[1]:.2f} ins={test[2]:.2f} per={test[4]:.2f}")

    # write csv
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved CSV to {out_csv}")

    # plot helper
    def plot_split(split: str, out_pdf: str):
        xs = [r["blank_penalty"] for r in rows]
        dels = [r[f"{split}_del"] for r in rows]
        ins  = [r[f"{split}_ins"] for r in rows]
        per  = [r[f"{split}_per"] for r in rows]

        plt.figure(figsize=(8, 5))
        plt.plot(xs, dels, label="DEL (%)")
        plt.plot(xs, ins,  label="INS (%)")
        plt.plot(xs, per,  label="PER (%)")
        plt.xlabel("Blank penalty")
        plt.ylabel("Rate (%)")
        plt.title(f"{split.upper()} error rates vs blank penalty")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_pdf)
        plt.close()
        print(f"Saved plot to {out_pdf}")

    plot_split("dev", "figs/p32_blank_penalty_dev.pdf")
    plot_split("test", "figs/p32_blank_penalty_test.pdf")


if __name__ == "__main__":
    main()

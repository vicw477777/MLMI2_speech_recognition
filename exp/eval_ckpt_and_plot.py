#!/usr/bin/env python3
from __future__ import annotations

import argparse
import random
import re
import csv
from pathlib import Path
from typing import Tuple, Dict, Any, Optional, List

import numpy as np
import torch
import torch.nn as nn
from torch.nn.functional import log_softmax
from torch.nn.utils.rnn import pad_sequence
import matplotlib.pyplot as plt

import models
from decoder import decode
from dataloader import get_dataloader
from utils import concat_inputs


LOSS_LINE_RE = re.compile(
    r"LOSS\s+train\s+([0-9.]+)\s+valid\s+([0-9.]+),\s+valid PER\s+([0-9.]+)%"
)
TEST_LINE_RE = re.compile(
    r"SUB:\s*([0-9.]+)%,\s*DEL:\s*([0-9.]+)%,\s*INS:\s*([0-9.]+)%,\s*COR:\s*([0-9.]+)%,\s*PER:\s*([0-9.]+)%"
)


def load_vocab(vocab_path: str) -> Dict[str, int]:
    vocab: Dict[str, int] = {}
    with open(vocab_path, "r") as f:
        for idx, line in enumerate(f):
            tok = line.rstrip("\n").strip()
            vocab[tok] = idx
    return vocab


def encode_targets(transcriptions: List[str], vocab: Dict[str, int]) -> Tuple[torch.Tensor, torch.Tensor]:
    targets = [torch.tensor([vocab[p] for p in t.split()], dtype=torch.long) for t in transcriptions]
    out_lens = torch.tensor([len(t) for t in targets], dtype=torch.long)
    targets = pad_sequence(targets, batch_first=True)
    return targets, out_lens


@torch.no_grad()
def compute_ctc_loss(model: nn.Module, args: Any, json_file: str) -> float:
    model.eval()
    loader = get_dataloader(json_file, args.batch_size, False)
    criterion = nn.CTCLoss(zero_infinity=True)

    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        inputs, in_lens, trans, _ = batch
        inputs = inputs.to(args.device)
        in_lens = in_lens.to(args.device)

        inputs, in_lens = concat_inputs(inputs, in_lens, factor=args.concat)

        targets, out_lens = encode_targets(trans, args.vocab)
        targets = targets.to(args.device)

        logits = model(inputs)
        logp = log_softmax(logits, dim=-1)

        loss = criterion(logp, targets, in_lens, out_lens)
        total_loss += float(loss.item())
        n_batches += 1

    return total_loss / max(1, n_batches)


def parse_training_log(log_path: str):
    lines = Path(log_path).read_text(errors="ignore").splitlines()

    epochs: List[int] = []
    train_loss: List[float] = []
    dev_loss: List[float] = []
    dev_per: List[float] = []

    for ln in lines:
        m = LOSS_LINE_RE.search(ln)
        if m:
            epochs.append(len(epochs) + 1)
            train_loss.append(float(m.group(1)))
            dev_loss.append(float(m.group(2)))
            dev_per.append(float(m.group(3)))

    if not epochs:
        raise RuntimeError(
            "No epoch summary lines found. Expected lines like: "
            "'LOSS train <x> valid <y>, valid PER <z>%'"
        )

    test_stats = None
    for ln in lines:
        m = TEST_LINE_RE.search(ln)
        if m:
            test_stats = {
                "SUB": float(m.group(1)),
                "DEL": float(m.group(2)),
                "INS": float(m.group(3)),
                "COR": float(m.group(4)),
                "PER": float(m.group(5)),
            }

    return epochs, train_loss, dev_loss, dev_per, test_stats


def write_csv(out_csv: Path, epochs, train_loss, dev_loss, dev_per):
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "dev_loss", "dev_PER"])
        for e, tl, dl, dp in zip(epochs, train_loss, dev_loss, dev_per):
            w.writerow([e, tl, dl, dp])


def plot_curves(
    epochs: List[int],
    train_loss: List[float],
    dev_loss: List[float],
    dev_per: List[float],
    outdir: Path,
    tag: str,
    ckpt_dev_loss: float,
    ckpt_test_loss: float,
    ckpt_dev_per: float,
    ckpt_test_per: float,
):
    outdir.mkdir(parents=True, exist_ok=True)

    # Loss curve
    plt.figure()
    plt.plot(epochs, train_loss, label="train (from log)")
    plt.plot(epochs, dev_loss, label="dev (from log)")
    plt.axhline(ckpt_dev_loss, label=f"ckpt dev loss {ckpt_dev_loss:.4f}")
    plt.axhline(ckpt_test_loss, label=f"ckpt test loss {ckpt_test_loss:.4f}")
    plt.xlabel("Epoch")
    plt.ylabel("CTC loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / f"{tag}_loss_curve.pdf")

    # PER curve
    plt.figure()
    plt.plot(epochs, dev_per, label="dev PER (from log)")

    # best dev PER epoch
    best_i = int(np.argmin(np.array(dev_per)))
    best_epoch = epochs[best_i]
    best_dev = dev_per[best_i]
    plt.scatter([best_epoch], [best_dev])
    plt.text(best_epoch, best_dev, f"best dev {best_dev:.2f}", va="bottom")

    # ckpt dev/test PER (usually equals best dev, but we mark explicitly)
    plt.scatter([best_epoch], [ckpt_dev_per])
    plt.text(best_epoch, ckpt_dev_per, f"ckpt dev {ckpt_dev_per:.2f}", va="bottom")
    plt.scatter([best_epoch], [ckpt_test_per])
    plt.text(best_epoch, ckpt_test_per, f"ckpt test {ckpt_test_per:.2f}", va="bottom")

    plt.xlabel("Epoch")
    plt.ylabel("PER")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / f"{tag}_per_curve.pdf")


def main():
    p = argparse.ArgumentParser("Evaluate a checkpoint on dev/test and plot curves from a training log")

    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--log", type=str, required=True)

    p.add_argument("--dev_json", type=str, default="json/dev_fbank.json")
    p.add_argument("--test_json", type=str, default="json/test_fbank.json")
    p.add_argument("--vocab_path", type=str, default="vocab_39.txt")
    p.add_argument("--phone_map", type=str, default="")

    # Must match the checkpoint run
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_layers", type=int, default=1)
    p.add_argument("--fbank_dims", type=int, default=23)
    p.add_argument("--model_dims", type=int, default=128)
    p.add_argument("--concat", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--bidirectional", type=int, default=1)

    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--outdir", type=str, default="figs")
    p.add_argument("--tag", type=str, default="baseline")

    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    args.device = "cuda:0" if torch.cuda.is_available() else "cpu"
    args.vocab = load_vocab(args.vocab_path)
    args.phone_map = args.phone_map

    model = models.BiLSTM(
        num_layers=args.num_layers,
        in_dims=args.fbank_dims * args.concat,
        hidden_dims=args.model_dims,
        out_dims=len(args.vocab),
        dropout=args.dropout,
        bidirectional=bool(args.bidirectional),
    ).to(args.device)

    model.load_state_dict(torch.load(args.ckpt, map_location=args.device))
    model.eval()

    dev_loss = compute_ctc_loss(model, args, args.dev_json)
    test_loss = compute_ctc_loss(model, args, args.test_json)

    dev_res = decode(model, args, args.dev_json)
    test_res = decode(model, args, args.test_json)

    print("Checkpoint:", args.ckpt)
    print(f"DEV  loss {dev_loss:.6f} | SUB {dev_res[0]:.2f}% DEL {dev_res[1]:.2f}% INS {dev_res[2]:.2f}% COR {dev_res[3]:.2f}% PER {dev_res[4]:.2f}%")
    print(f"TEST loss {test_loss:.6f} | SUB {test_res[0]:.2f}% DEL {test_res[1]:.2f}% INS {test_res[2]:.2f}% COR {test_res[3]:.2f}% PER {test_res[4]:.2f}%")

    epochs, train_loss, dev_loss_curve, dev_per, parsed_test = parse_training_log(args.log)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    csv_path = outdir / f"{args.tag}_epoch_curves.csv"
    write_csv(csv_path, epochs, train_loss, dev_loss_curve, dev_per)

    plot_curves(
        epochs=epochs,
        train_loss=train_loss,
        dev_loss=dev_loss_curve,
        dev_per=dev_per,
        outdir=outdir,
        tag=args.tag,
        ckpt_dev_loss=dev_loss,
        ckpt_test_loss=test_loss,
        ckpt_dev_per=float(dev_res[4]),
        ckpt_test_per=float(test_res[4]),
    )

    print("Saved:")
    print(csv_path)
    print(outdir / f"{args.tag}_loss_curve.pdf")
    print(outdir / f"{args.tag}_per_curve.pdf")

    if parsed_test is not None:
        print("Parsed TEST from log (if present):", parsed_test)


if __name__ == "__main__":
    main()


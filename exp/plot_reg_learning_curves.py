#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


def moving_average(x: np.ndarray, w: int) -> np.ndarray:
    if w <= 1:
        return x
    w = min(w, len(x))
    kernel = np.ones(w, dtype=float) / float(w)
    return np.convolve(x, kernel, mode="same")


def read_epoch_curves(csv_path: str):
    epochs, train_loss, dev_loss, dev_per = [], [], [], []
    with open(csv_path, "r", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            # accept both dev_PER and dev_per
            per_key = "dev_PER" if "dev_PER" in row else ("dev_per" if "dev_per" in row else None)
            if per_key is None:
                raise KeyError(f"Neither 'dev_PER' nor 'dev_per' found in CSV columns: {list(row.keys())}")

            epochs.append(int(row["epoch"]))
            train_loss.append(float(row["train_loss"]))
            dev_loss.append(float(row["dev_loss"]))
            dev_per.append(float(row[per_key]))

    return np.array(epochs), np.array(train_loss), np.array(dev_loss), np.array(dev_per)


def main():
    ap = argparse.ArgumentParser(description="Compare learning curves from multiple *_epoch_curves.csv files")
    ap.add_argument("--csvs", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--out", default="figs/learning_curves_compare.pdf")
    ap.add_argument("--show_train", action="store_true", help="Also plot train loss (dashed)")
    ap.add_argument("--smooth", type=int, default=1, help="Moving-average window (1 = no smoothing)")
    args = ap.parse_args()

    if len(args.csvs) != len(args.labels):
        raise SystemExit("Error: --csvs and --labels must have the same length")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8.2, 6.2))
    ax0, ax1 = axes

    for csv_path, lab in zip(args.csvs, args.labels):
        ep, tr, dv, per = read_epoch_curves(csv_path)

        tr_s  = moving_average(tr,  args.smooth)
        dv_s  = moving_average(dv,  args.smooth)
        per_s = moving_average(per, args.smooth)

        ax0.plot(ep, dv_s, label=f"{lab} dev")
        if args.show_train:
            ax0.plot(ep, tr_s, linestyle="--", alpha=0.7, label=f"{lab} train")

        ax1.plot(ep, per_s, label=lab)

    ax0.set_ylabel("CTC loss")
    ax1.set_ylabel("PER")
    ax1.set_xlabel("Epoch")
    ax0.legend()
    ax1.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    print("Saved:", out_path)


if __name__ == "__main__":
    main()

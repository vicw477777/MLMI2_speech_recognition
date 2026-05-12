#!/usr/bin/env python3
"""
3.2.4 helper: make a DEV/TEST PER comparison bar chart by manually providing numbers.

Example:
  python p324_per_barplot.py \
    --out figs/p324_per_compare.pdf \
    --rows "CTC-39-best,20.04,21.63" \
          "CTC-61(best)->map39,20.41,21.84"
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


def parse_row(s: str):
    # format: name,dev_per,test_per
    parts = [p.strip() for p in s.split(",")]
    if len(parts) != 3:
        raise ValueError(f"Bad --rows item: {s}. Expected 'name,dev_per,test_per'")
    name = parts[0]
    dev = float(parts[1])
    test = float(parts[2])
    return name, dev, test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", nargs="+", required=True,
                    help='Each row: "name,dev_per,test_per" (e.g. "CTC-39,20.04,21.63")')
    ap.add_argument("--out", default="figs/p324_per_compare.pdf")
    ap.add_argument("--title", default="PER comparison (DEV/TEST)")
    args = ap.parse_args()

    labels, devs, tests = [], [], []
    for r in args.rows:
        name, dev, test = parse_row(r)
        labels.append(name)
        devs.append(dev)
        tests.append(test)

    labels = np.array(labels)
    devs = np.array(devs, dtype=float)
    tests = np.array(tests, dtype=float)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    x = np.arange(len(labels))
    width = 0.38

    plt.figure(figsize=(max(8, len(labels) * 1.3), 5))
    plt.bar(x - width/2, devs, width, label="DEV PER")
    plt.bar(x + width/2, tests, width, label="TEST PER")
    plt.xticks(x, labels, rotation=20, ha="right")
    plt.ylabel("PER (%)")
    plt.title(args.title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.out, dpi=200)
    print(f"[saved] {args.out}")

    # also print a tiny table for copy-paste
    print("\nname\tdev_per\ttest_per")
    for name, d, t in zip(labels.tolist(), devs.tolist(), tests.tolist()):
        print(f"{name}\t{d:.2f}\t{t:.2f}")


if __name__ == "__main__":
    main()

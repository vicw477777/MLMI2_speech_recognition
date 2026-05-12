#!/usr/bin/env python3
import argparse
import matplotlib.pyplot as plt

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figs/opt_best_compare.pdf")
    args = ap.parse_args()

    # Best-of comparison (from your table)
    # SGD plateau scheduler: DEV 27.16, TEST 27.98
    # Best Adam (lr=3e-3):   DEV 27.84, TEST 28.56
    # Baseline SGD const:    DEV 28.54, TEST 29.61
    labels = ["SGD + plateau", "Adam (best lr)", "SGD (constant)"]
    dev =  [27.16, 27.84, 28.54]
    test = [27.98, 28.56, 29.61]

    x = list(range(len(labels)))
    w = 0.38

    plt.figure(figsize=(7.6, 3.8))
    plt.bar([i - w/2 for i in x], dev, width=w, label="dev PER")
    plt.bar([i + w/2 for i in x], test, width=w, label="test PER")
    plt.xticks(x, labels, rotation=15, ha="right")
    plt.ylabel("PER")
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.out)
    print("Saved:", args.out)

if __name__ == "__main__":
    main()

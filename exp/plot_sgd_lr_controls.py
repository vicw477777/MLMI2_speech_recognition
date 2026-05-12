#!/usr/bin/env python3
import argparse
import matplotlib.pyplot as plt

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figs/sgd_lr_controls.pdf")
    args = ap.parse_args()

    # From your table (pick the clean entries)
    labels = ["SGD const (0.5)", "SGD plateau", "SGD lr=0.2", "SGD halve"]
    dev  =   [28.54,            27.16,         28.59,       29.28]
    test =   [29.61,            27.98,         30.14,       30.27]

    x = list(range(len(labels)))
    w = 0.38

    plt.figure(figsize=(8.3, 3.8))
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

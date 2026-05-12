#!/usr/bin/env python3
import argparse
import matplotlib.pyplot as plt

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figs/per_vs_params.pdf")
    args = ap.parse_args()

    # Pick representative points from your Table 4 (3.1.3)
    # You can add more points if you want, but keep it readable.

    points = [
        ("UniLSTM",        83496,    41.72),
        ("Baseline",       166952,   29.61),
        ("1-layer-512",    2240552,  28.17),
        ("2-layer-128",    562216,   25.26),
        ("2-layer-512 best", 8540200, 22.92),
    ]

    x = [p[1] for p in points]
    y = [p[2] for p in points]
    labels = [p[0] for p in points]

    plt.figure(figsize=(7.4, 3.8))
    plt.scatter(x, y)

    for xi, yi, lab in zip(x, y, labels):
        plt.text(xi, yi, " " + lab, va="center")

    plt.xscale("log")
    plt.xlabel("Number of parameters (log scale)")
    plt.ylabel("Test PER")
    plt.tight_layout()
    plt.savefig(args.out)
    print("Saved:", args.out)

if __name__ == "__main__":
    main()

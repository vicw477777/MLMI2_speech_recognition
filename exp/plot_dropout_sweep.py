#!/usr/bin/env python3
import argparse
import matplotlib.pyplot as plt

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figs/dropout_sweep_per.pdf")
    args = ap.parse_args()

    # dropout sweep (clip=0)
    dropout = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
    dev_per = [28.54, 30.25, 28.52, 29.70, 29.95, 33.02]
    test_per = [29.61, 31.84, 29.34, 30.42, 30.78, 33.43]

    plt.figure()
    plt.plot(dropout, dev_per, marker="o", label="dev PER")
    plt.plot(dropout, test_per, marker="o", label="test PER")
    plt.xlabel("Dropout rate")
    plt.ylabel("PER")
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.out)
    print("Saved:", args.out)

if __name__ == "__main__":
    main()

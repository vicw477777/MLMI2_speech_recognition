#!/usr/bin/env python3
import argparse
import matplotlib.pyplot as plt

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figs/adam_lr_sweep.pdf")
    args = ap.parse_args()

    # Adam lr sweep (from your table)
    # Please keep only the unique, reliable entries you want to claim in the report.
    # I include the key ones visible in your screenshot:
    # lr=3e-4  -> DEV 33.88 TEST 34.66  (very poor)
    # lr=1e-3  -> DEV 33.88 TEST 34.66  (very poor)
    # lr=1.5e-3-> DEV 27.50 TEST 29.00
    # lr=3e-3  -> DEV 27.84 TEST 28.56
    # If you have lr=2e-3 with DEV 27.84 TEST 28.56 shown, add it as well.
    lrs  = [3e-4, 1e-3, 1.5e-3, 3e-3]
    dev  = [33.88, 33.88, 27.50, 27.84]
    test = [34.66, 34.66, 29.00, 28.56]

    plt.figure(figsize=(7.2, 3.8))
    plt.semilogx(lrs, dev, marker="o", label="dev PER")
    plt.semilogx(lrs, test, marker="o", label="test PER")
    plt.xlabel("Adam initial learning rate")
    plt.ylabel("PER")
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.out)
    print("Saved:", args.out)

if __name__ == "__main__":
    main()

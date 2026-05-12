#!/usr/bin/env python3
import argparse
import matplotlib.pyplot as plt

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figs/2layerwide_dropout_sensitivity.pdf")
    args = ap.parse_args()

    # Example subset from your table, fill in with your exact rows
    # Format: (dropout, dev_per, test_per, tag)
    rows = [
        (0.3, 21.68, 22.92, "sgd lr0.5 clip5"),
        (0.1, 21.82, 23.06, "sgd lr0.5 clip2"),
        (0.0, 22.94, 23.98, "sgd lr0.5 clip0"),
        (0.3, 23.49, 24.86, "sgd lr0.2 clip0"),
        (0.1, 22.43, 23.55, "sgd+plateau lr0.5 clip2"),
    ]

    x = [r[0] for r in rows]
    dev = [r[1] for r in rows]
    test = [r[2] for r in rows]

    plt.figure(figsize=(7.4, 3.8))
    plt.plot(x, dev, marker="o", label="dev PER")
    plt.plot(x, test, marker="o", label="test PER")
    plt.xlabel("Dropout rate")
    plt.ylabel("PER")
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.out)
    print("Saved:", args.out)

if __name__ == "__main__":
    main()

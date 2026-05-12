#!/usr/bin/env python3
import argparse
import matplotlib.pyplot as plt

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figs/clip_sweep_per.pdf")
    args = ap.parse_args()

    # clip sweep (dropout=0)
    clip = [0, 2, 5, 10]
    dev_per = [28.54, 28.14, 28.36, 28.76]
    test_per = [29.61, 29.39, 29.42, 29.88]

    plt.figure()
    plt.plot(clip, dev_per, marker="o", label="dev PER")
    plt.plot(clip, test_per, marker="o", label="test PER")
    plt.xlabel("Gradient clipping threshold")
    plt.ylabel("PER")
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.out)
    print("Saved:", args.out)

if __name__ == "__main__":
    main()

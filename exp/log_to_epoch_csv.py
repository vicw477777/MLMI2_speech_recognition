#!/usr/bin/env python3
import argparse
import csv
import re
from pathlib import Path

# matches: "LOSS train 0.1234 valid 0.5678, valid PER 12.34%"
LINE_RE = re.compile(r"LOSS train ([0-9.]+) valid ([0-9.]+), valid PER ([0-9.]+)%")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    log_path = Path(args.log)
    out_path = Path(args.out)

    lines = log_path.read_text(errors="ignore").splitlines()
    rows = []
    epoch = 0

    for line in lines:
        m = LINE_RE.search(line)
        if not m:
            continue
        epoch += 1
        tr = float(m.group(1))
        dv = float(m.group(2))
        per = float(m.group(3))
        rows.append((epoch, tr, dv, per))

    if not rows:
        raise RuntimeError("No epoch summary lines matched. Check the log format or regex.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        w = csv.writer(f)
        # IMPORTANT: match your existing plotting code
        w.writerow(["epoch", "train_loss", "dev_loss", "dev_PER"])
        w.writerows(rows)

    best = min(rows, key=lambda r: r[3])
    print(f"Wrote {len(rows)} epochs to {out_path}")
    print(f"Best dev PER = {best[3]:.2f}% at epoch {best[0]}")

if __name__ == "__main__":
    main()

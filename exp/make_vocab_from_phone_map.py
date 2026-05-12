# make_vocab_from_phone_map.py
import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phone_map", required=True, help="path to phone_map (61->39)")
    ap.add_argument("--out", default="vocab_61.txt")
    args = ap.parse_args()

    phones = []
    with open(args.phone_map, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if ":" not in line:
                continue
            src = line.split(":", 1)[0].strip()
            if src and src not in phones:
                phones.append(src)

    # write: blank token first as an EMPTY LINE
    with open(args.out, "w") as f:
        f.write("\n")  # blank token = ""
        for p in phones:
            f.write(p + "\n")

    print(f"Wrote {len(phones)} phones + blank to {args.out}")


if __name__ == "__main__":
    main()

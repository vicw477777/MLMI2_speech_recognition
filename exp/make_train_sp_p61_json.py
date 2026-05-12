# make_train_sp_p61_json.py
import argparse
import json
from copy import deepcopy


def norm_utt(u: str) -> str:
    u = u.replace(".WAV", "").replace(".wav", "")
    u = u.strip()
    return u.lower()


def strip_speed_suffix(u: str) -> str:
    # handle keys like "..._sp09" or "..._sp11"
    for suf in ["_sp09", "_sp11", "-sp09", "-sp11"]:
        if u.endswith(suf):
            return u[: -len(suf)]
    return u


def get_phn_field(d: dict) -> str:
    # training jsons usually store as d["phn"]
    for k in ["phn", "phones", "trans", "label", "target"]:
        if k in d:
            v = d[k]
            if isinstance(v, list):
                return " ".join(v)
            return str(v)
    raise KeyError(f"Cannot find phone transcription field in entry keys={list(d.keys())}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_sp_json", required=True, help="e.g. json/train_fbank_sp.json (39 phones)")
    ap.add_argument("--train_p61_json", required=True, help="e.g. json/train_p61.json (61 phones)")
    ap.add_argument("--out_json", default="json/train_fbank_sp_p61.json")
    args = ap.parse_args()

    base = json.load(open(args.base_sp_json, "r"))
    p61 = json.load(open(args.train_p61_json, "r"))

    # build lookup for p61 transcriptions
    p61_map = {}
    for utt, meta in p61.items():
        p61_map[norm_utt(utt)] = get_phn_field(meta)

    out = {}
    missing = 0

    for utt, meta in base.items():
        meta2 = deepcopy(meta)

        base_utt = strip_speed_suffix(utt)
        key = norm_utt(base_utt)

        if key not in p61_map:
            # sometimes base json keys differ slightly; try also without speaker separators etc.
            missing += 1
            continue

        meta2["phn"] = p61_map[key]  # overwrite as 61-phone transcription
        out[utt] = meta2

    if missing > 0:
        print(f"[WARN] {missing} utterances not matched. "
              f"Your key format may differ between base_sp_json and train_p61_json.")
        print("You can print a few keys from both files and adjust norm_utt()/strip_speed_suffix().")

    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)

    print(f"Wrote {len(out)} entries to {args.out_json}")


if __name__ == "__main__":
    main()

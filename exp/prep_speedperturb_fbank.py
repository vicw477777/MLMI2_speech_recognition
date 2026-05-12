# prep_speedperturb_fbank.py
# Speed perturbation (rates 0.9 and 1.1) WITHOUT torchaudio.sox_effects
# Resume-capable: skip already generated feature files + reuse existing json/train_fbank_sp.json

import json
from pathlib import Path
from typing import Dict, Any, List

import torch
import torchaudio
import torchaudio.compliance.kaldi as kaldi


def get_wav_path(meta: Dict[str, Any]) -> str:
    """Try common keys for wav path in train.json entries."""
    for k in ("wav", "wav_path", "audio", "path"):
        if k in meta:
            return meta[k]
    raise KeyError(f"Cannot find wav path field in keys: {list(meta.keys())}")


def strip_wav_ext(utt_id: str) -> str:
    """'FVFB0_SX222.WAV' -> 'FVFB0_SX222'"""
    s = utt_id
    if s.lower().endswith(".wav"):
        s = s[:-4]
    return s


def utt_tail_for_filename(fbank_id: str) -> str:
    """'FVFB0_SX222' -> 'SX222' (store under speaker folder FVFB0)"""
    if "_" in fbank_id:
        return fbank_id.split("_", 1)[1]
    return fbank_id


def speed_perturb_by_resample(wav: torch.Tensor, sr: int, speed: float) -> torch.Tensor:
    """
    Speed perturb WITHOUT sox:
    Resample waveform to sr' = sr / speed, but KEEP feature extractor sample_frequency=sr.
    """
    if speed <= 0:
        raise ValueError("speed must be positive")
    new_sr = int(round(sr / speed))
    return torchaudio.functional.resample(wav, sr, new_sr)


def make_fbank(wav: torch.Tensor, sr: int, num_mel_bins: int = 23) -> torch.Tensor:
    feats = kaldi.fbank(
        wav,
        num_mel_bins=num_mel_bins,
        sample_frequency=sr,
        dither=0.0,
        energy_floor=0.0,
    )
    return feats


def tag_for_speed(s: float) -> str:
    if abs(s - 0.9) < 1e-6:
        return "sp09"
    if abs(s - 1.1) < 1e-6:
        return "sp11"
    return f"sp{int(round(s * 100)):02d}"


def main():
    train_json = Path("json/train.json")                  # wav meta
    base_fbank_json = Path("json/train_fbank.json")       # original fbank json
    out_json = Path("json/train_fbank_sp.json")           # merged output json
    out_root = Path("fbanks/train_sp")                    # augmented feature root

    speeds: List[float] = [0.9, 1.1]
    target_sr = 16000
    num_mel_bins = 23
    print_every = 200

    if not base_fbank_json.exists():
        raise FileNotFoundError(f"Missing {base_fbank_json} (run your normal fbank prep first).")
    base = json.loads(base_fbank_json.read_text())

    if not train_json.exists():
        raise FileNotFoundError(f"Missing {train_json}.")
    meta_all = json.loads(train_json.read_text())

    out_root.mkdir(parents=True, exist_ok=True)

    # ---- Resume support: load existing augmented json if present
    merged = dict(base)
    if out_json.exists():
        try:
            existing_aug = json.loads(out_json.read_text())
            # Keep all base entries + whatever augmented entries already written
            merged.update(existing_aug)
            print(f"🔁 Resume: loaded existing {out_json} with {len(existing_aug)} entries")
        except Exception as e:
            print(f"⚠️ Could not parse existing {out_json}, will regenerate. Error: {e}")

    total = len(meta_all)
    made = 0
    skipped = 0

    for i, (utt_id_raw, meta) in enumerate(meta_all.items(), start=1):
        fbank_id = strip_wav_ext(utt_id_raw)  # e.g. FVFB0_SX222
        spk_id = meta["spk_id"]
        phn = meta["phn"]

        spk_dir = out_root / spk_id
        spk_dir.mkdir(parents=True, exist_ok=True)
        utt_tail = utt_tail_for_filename(fbank_id)

        # For each speed, decide if we need to compute
        need_any = False
        targets_to_make = []

        for s in speeds:
            tag = tag_for_speed(float(s))
            feat_path = (spk_dir / f"{utt_tail}_{tag}").resolve()
            new_id = f"{fbank_id}_{tag}"

            # If feature file exists AND json entry already present -> skip
            if feat_path.exists() and (new_id in merged):
                skipped += 1
                continue

            # Otherwise we need to (re)create entry (and feature if missing)
            need_any = True
            targets_to_make.append((float(s), tag, feat_path, new_id))

        if not need_any:
            if print_every and (i % print_every == 0 or i == total):
                print(f"[speed-perturb] {i}/{total} processed (resume: mostly skipping)")
            continue

        # Only load wav if we still need to make something for this utterance
        wav_path = get_wav_path(meta)
        wav, sr = torchaudio.load(wav_path)  # [C, T]
        if wav.size(0) > 1:
            wav = wav[:1, :]  # mono

        if sr != target_sr:
            wav = torchaudio.functional.resample(wav, sr, target_sr)
            sr = target_sr

        for s, tag, feat_path, new_id in targets_to_make:
            # If feature already exists but json entry missing, don't recompute
            if not feat_path.exists():
                wav_sp = speed_perturb_by_resample(wav, sr, s)
                feats = make_fbank(wav_sp, sr, num_mel_bins=num_mel_bins)
                torch.save(feats, feat_path)
            else:
                # For duration we still want a valid number; load the wav_sp length would be expensive.
                # Use stored feature frames to approximate duration: frames*0.01 is close for 10ms shift,
                # but safer: just compute duration from original meta if present; else omit.
                pass

            # Duration: if you want exact duration, we can compute from wav_sp; but that costs compute.
            # Here we compute exact duration only if we had to compute wav_sp anyway.
            if feat_path.exists():
                # If we computed wav_sp above, we have it in scope only in that branch; so do a cheap duration.
                # Load the feature and estimate duration ~ frames * 0.01 sec (kaldi default frame_shift=10ms).
                # This is good enough for your pipeline, and duration isn't used for training anyway.
                feats_tmp = torch.load(feat_path)
                duration = float(feats_tmp.shape[0]) * 0.01
            else:
                duration = float(meta.get("duration", 0.0))

            merged[new_id] = {
                "fbank": str(feat_path),
                "spk_id": spk_id,
                "duration": duration,
                "phn": phn,
            }
            made += 1

        if print_every and (i % print_every == 0 or i == total):
            print(f"[speed-perturb] {i}/{total} processed (made={made}, skipped={skipped})")

        # Optional: periodically flush json so interruption still keeps progress
        if i % 500 == 0:
            out_json.write_text(json.dumps(merged, indent=2))

    out_json.write_text(json.dumps(merged, indent=2))
    print(f"✅ Wrote {out_json}  (#total={len(merged)}, made={made}, skipped={skipped})")
    print(f"✅ Augmented fbanks root: {out_root.resolve()}")


if __name__ == "__main__":
    main()

# prep_fbank.py
import json
from pathlib import Path
from typing import Dict, Any

import torch
import torchaudio
from torchaudio.compliance.kaldi import fbank


def get_wav_path(ex: Dict[str, Any]) -> str:
    """Find waveform path field in the original json entry."""
    for k in ("wav", "wav_path", "audio", "path"):
        if k in ex:
            return ex[k]
    raise KeyError(f"Cannot find wav path field in keys: {list(ex.keys())}")


def strip_wav_ext(utt_id: str) -> str:
    """
    Make FBank_ID key match the handout example:
      'FVFB0_SX222.WAV' -> 'FVFB0_SX222'
    """
    s = utt_id
    if s.lower().endswith(".wav"):
        s = s[:-4]
    return s


def utt_tail_for_filename(fbank_id: str) -> str:
    """
    Make filename match the handout example path:
      fbank_id='FVFB0_SX222' -> filename 'SX222' under folder 'FVFB0'
    """
    if "_" in fbank_id:
        return fbank_id.split("_", 1)[1]
    return fbank_id  # fallback


def make_fbank_json(
    in_json: Path,
    out_json: Path,
    out_root: Path,
    num_mel_bins: int = 23,
    sample_rate: int = 16000,
    print_every: int = 200,
) -> None:
    """
    Create *_fbank.json with format (matching the handout example):

    {
      FBank_ID: {
        "fbank": ABS_PATH_TO_FEATURE_FILE,
        "duration": ...,
        "spk_id": ...,
        "phn": "..."
      },
      ...
    }

    Feature path format:
      <exp>/fbanks/<split>/<spk_id>/<utt_tail>
    (no .pt, no .WAV)
    """
    out_root.mkdir(parents=True, exist_ok=True)
    data = json.loads(in_json.read_text())
    new_data: Dict[str, Dict[str, Any]] = {}

    total = len(data)
    for i, (utt_id, ex) in enumerate(data.items(), start=1):
        # ---- IDs & metadata ----
        fbank_id = strip_wav_ext(utt_id)     # key like "FVFB0_SX222"
        spk_id = ex["spk_id"]
        duration = ex["duration"]
        phn = ex["phn"]

        # ---- waveform -> fbank ----
        wav_path = get_wav_path(ex)
        wav, sr = torchaudio.load(wav_path)  # (C,T)
        if wav.shape[0] > 1:
            wav = wav[:1]                    # mono

        if sr != sample_rate:
            wav = torchaudio.functional.resample(wav, sr, sample_rate)
            sr = sample_rate

        feats = fbank(
            wav,
            num_mel_bins=num_mel_bins,
            sample_frequency=sr,
        )  # (frames, num_mel_bins)

        # ---- save feature file exactly like example style ----
        spk_dir = out_root / spk_id
        spk_dir.mkdir(parents=True, exist_ok=True)

        utt_tail = utt_tail_for_filename(fbank_id)   # "SX222"
        feat_path = spk_dir / utt_tail               # no extension
        torch.save(feats, feat_path)

        new_data[fbank_id] = {
            "fbank": str(feat_path.resolve()),  # example uses absolute path
            "duration": duration,
            "spk_id": spk_id,
            "phn": phn,
        }

        if print_every and (i % print_every == 0 or i == total):
            print(f"[{out_root.name}] {i}/{total} processed")

    out_json.write_text(json.dumps(new_data, indent=2))
    print(f"✅ Wrote {out_json}  (#utt={len(new_data)})")


if __name__ == "__main__":
    base = Path(".")
    json_dir = base / "json"
    fb_root = base / "fbanks"

    make_fbank_json(json_dir / "train.json", json_dir / "train_fbank.json", fb_root / "train", 23)
    make_fbank_json(json_dir / "dev.json",   json_dir / "dev_fbank.json",   fb_root / "dev",   23)
    make_fbank_json(json_dir / "test.json",  json_dir / "test_fbank.json",  fb_root / "test",  23)

# decoder.py
from __future__ import annotations

import os
from functools import lru_cache
from typing import Dict, Optional, List

import torch
from jiwer import compute_measures, cer

from dataloader import get_dataloader
from utils import concat_inputs


def _get_blank_id(vocab: dict) -> int:
    # blank token is typically "" at id 0; sometimes "_" at id 0
    if "" in vocab:
        return vocab[""]
    if "_" in vocab:
        return vocab["_"]
    return 0


@lru_cache(maxsize=8)
def _load_phone_map(phone_map_path: str) -> Dict[str, str]:
    """
    phone_map file format (typical):
        aa: aa
        ao: aa
        bcl: sil
    Return dict src->tgt.
    """
    mp: Dict[str, str] = {}
    if not phone_map_path:
        return mp
    if not os.path.exists(phone_map_path):
        raise FileNotFoundError(f"--phone_map not found: {phone_map_path}")

    with open(phone_map_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if ":" not in line:
                # allow whitespace separated "src tgt" as fallback
                parts = line.split()
                if len(parts) == 2:
                    mp[parts[0]] = parts[1]
                continue
            src, tgt = line.split(":", 1)
            src = src.strip()
            tgt = tgt.strip()
            if src:
                mp[src] = tgt
    return mp


def _apply_phone_map_to_sent(sent: str, phone_map: Dict[str, str]) -> str:
    """
    sent: "aa bcl t ..."
    map token-wise.
    """
    if not phone_map:
        return sent
    toks = sent.split()
    toks2 = [phone_map.get(t, t) for t in toks]
    return " ".join(toks2)


def decode(
    model,
    args,
    json_file: str,
    char: bool = False,
    blank_penalty: float = 0.0,
    phone_map_path: Optional[str] = None,
):
    """
    Greedy decoding with:
      - optional blank penalty (logit domain)
      - optional phone_map mapping (61->39) before scoring

    If phone_map_path is None:
      try to use args.phone_map if present.
    """
    idx2sym = {y: x for x, y in args.vocab.items()}
    blank_id = _get_blank_id(args.vocab)

    # load phone_map once (if provided)
    if phone_map_path is None:
        phone_map_path = getattr(args, "phone_map", "") or ""
    phone_map = _load_phone_map(phone_map_path) if phone_map_path else {}

    loader = get_dataloader(json_file, 1, False)
    stats = [0.0, 0.0, 0.0, 0.0]  # sub, del, ins, hit

    for batch in loader:
        inputs, in_lens, trans, _ = batch
        inputs = inputs.to(args.device)
        in_lens = in_lens.to(args.device)
        inputs, in_lens = concat_inputs(inputs, in_lens, factor=args.concat)

        with torch.no_grad():
            logits = model(inputs)  # [T,B,V]

            # blank penalty in logit domain
            if blank_penalty and blank_penalty != 0.0:
                logits[:, :, blank_id] = logits[:, :, blank_id] - float(blank_penalty)

            pred = torch.argmax(logits, dim=-1).transpose(0, 1)  # [B,T]

        # ids -> tokens
        out_tokens: List[List[str]] = [[idx2sym[i] for i in seq] for seq in pred.tolist()]

        # collapse repeats
        out_tokens = [[v for i, v in enumerate(seq) if i == 0 or v != seq[i - 1]] for seq in out_tokens]

        # remove blanks
        def is_blank(tok: str) -> bool:
            return (tok == "") or (tok == "_")

        out_tokens = [[tok for tok in seq if not is_blank(tok)] for seq in out_tokens]

        # join
        outputs = [" ".join(seq) for seq in out_tokens]

        # ===== 61->39 mapping BEFORE scoring (for comparable PER) =====
        if phone_map:
            outputs = [_apply_phone_map_to_sent(s, phone_map) for s in outputs]
            trans_mapped = [_apply_phone_map_to_sent(s, phone_map) for s in trans]
        else:
            trans_mapped = trans

        if char:
            cur = cer(trans_mapped, outputs, return_dict=True)
        else:
            cur = compute_measures(trans_mapped, outputs)

        stats[0] += cur["substitutions"]
        stats[1] += cur["deletions"]
        stats[2] += cur["insertions"]
        stats[3] += cur["hits"]

    total = stats[0] + stats[1] + stats[3]
    sub = stats[0] / total * 100
    dele = stats[1] / total * 100
    ins = stats[2] / total * 100
    cor = stats[3] / total * 100
    err = (stats[0] + stats[1] + stats[2]) / total * 100
    return sub, dele, ins, cor, err

# trainer.py
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import torch
from torch.nn import CTCLoss
from torch.nn.functional import log_softmax
from torch.nn.utils import clip_grad_norm_
from torch.nn.utils.rnn import pad_sequence
from torch.optim import SGD, Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

from dataloader import get_dataloader
from decoder import decode
from utils import concat_inputs


def _encode_targets(transcriptions: list[str], vocab: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Convert list[str] (space-separated phones) -> padded targets + lengths.
    targets: [B, maxL] (Long)
    out_lens: [B] (Long)
    """
    targets = [
        torch.tensor([vocab[p] for p in t.split()], dtype=torch.long)
        for t in transcriptions
    ]
    out_lens = torch.tensor([len(t) for t in targets], dtype=torch.long)
    targets = pad_sequence(targets, batch_first=True)  # [B, maxL]
    return targets, out_lens


def train(model, args):
    torch.manual_seed(args.seed)

    train_loader = get_dataloader(args.train_json, args.batch_size, True)
    dev_loader = get_dataloader(args.dev_json, args.batch_size, False)

    criterion = CTCLoss(zero_infinity=True)

    # Optimiser
    if args.optim == "adam":
        optimiser = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    else:
        optimiser = SGD(
            model.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )

    scheduler = None
    if getattr(args, "plateau_scheduler", False):
        # Reduce LR when dev loss stops improving (patience=0 => immediate)
        scheduler = ReduceLROnPlateau(optimiser, mode="min", patience=0, factor=0.5)

    def get_lr() -> float:
        return float(optimiser.param_groups[0]["lr"])

    def train_one_epoch(epoch: int) -> float:
        running_loss = 0.0
        last_loss = 0.0

        for idx, batch in enumerate(train_loader):
            inputs, in_lens, trans, _ = batch
            inputs = inputs.to(args.device)
            in_lens = in_lens.to(args.device)

            inputs, in_lens = concat_inputs(inputs, in_lens, factor=args.concat)

            targets, out_lens = _encode_targets(trans, args.vocab)
            targets = targets.to(args.device)

            optimiser.zero_grad(set_to_none=True)
            logits = model(inputs)
            logp = log_softmax(logits, dim=-1)

            loss = criterion(logp, targets, in_lens, out_lens)
            loss.backward()

            if args.gradclip is not None and args.gradclip > 0:
                clip_grad_norm_(model.parameters(), max_norm=args.gradclip)

            optimiser.step()

            running_loss += float(loss.item())
            if (idx + 1) % args.report_interval == 0:
                last_loss = running_loss / args.report_interval
                print(f"  batch {idx+1} loss: {last_loss:.5f} (lr={get_lr():.3g})")
                running_loss = 0.0

        return last_loss

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    ckpt_dir = Path(f"checkpoints/{timestamp}")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_per = 1e9
    best_path = None
    prev_dev_loss = None

    for epoch in range(args.num_epochs):
        print(f"EPOCH {epoch + 1} (lr={get_lr():.3g}):")

        model.train(True)
        avg_train_loss = train_one_epoch(epoch)

        # Dev loss
        model.train(False)
        dev_loss_sum = 0.0
        with torch.no_grad():
            for batch in dev_loader:
                inputs, in_lens, trans, _ = batch
                inputs = inputs.to(args.device)
                in_lens = in_lens.to(args.device)

                inputs, in_lens = concat_inputs(inputs, in_lens, factor=args.concat)

                targets, out_lens = _encode_targets(trans, args.vocab)
                targets = targets.to(args.device)

                logp = log_softmax(model(inputs), dim=-1)
                dev_loss = criterion(logp, targets, in_lens, out_lens)
                dev_loss_sum += float(dev_loss.item())

        avg_dev_loss = dev_loss_sum / len(dev_loader)

        # Scheduler options:
        if scheduler is not None:
            scheduler.step(avg_dev_loss)
        elif getattr(args, "halve_on_dev_up", False) and prev_dev_loss is not None and avg_dev_loss > prev_dev_loss:
            for pg in optimiser.param_groups:
                pg["lr"] *= 0.5
            print(f"  dev loss up: {prev_dev_loss:.5f} -> {avg_dev_loss:.5f}, halve lr to {get_lr():.3g}")

        prev_dev_loss = avg_dev_loss

        # Dev decode PER
        dev_decode = decode(model, args, args.dev_json)
        dev_per = float(dev_decode[4])

        print(f"LOSS train {avg_train_loss:.5f} valid {avg_dev_loss:.5f}, valid PER {dev_per:.2f}%")

        if dev_per < best_per:
            best_per = dev_per
            best_path = str(ckpt_dir / f"model_{epoch + 1}")
            torch.save(model.state_dict(), best_path)

    # Fallback
    if best_path is None:
        best_path = str(ckpt_dir / "model_last")
        torch.save(model.state_dict(), best_path)

    return best_path

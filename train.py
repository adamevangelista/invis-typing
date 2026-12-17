import argparse
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from rapidfuzz.distance import Levenshtein
from torch.utils.data import DataLoader

from invis_typing.data import TypingDataset, build_samples, collate, feature_stats, load_sessions
from invis_typing.decoder import greedy_decode
from invis_typing.features import FEATURE_DIM
from invis_typing.model import TypingModel, load_model, save_model
from invis_typing.vocab import BLANK, VOCAB_SIZE


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="checkpoints/model.pt")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--hidden", type=int, default=192)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--val-fraction", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--resume", default=None)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--augment-below-cer", type=float, default=0.9)
    return p.parse_args()


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def split_sessions(sessions, fraction, seed):
    sessions = list(sessions)
    random.Random(seed).shuffle(sessions)
    if len(sessions) < 2:
        return sessions, []
    n_val = max(1, int(round(len(sessions) * fraction)))
    return sessions[n_val:], sessions[:n_val]


def to_string(ids):
    return "".join(chr(0x100 + int(i)) for i in ids)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss, batches, edits, chars = 0.0, 0, 0, 0
    for feats, lengths, targets, target_lengths in loader:
        feats = feats.to(device)
        log_probs, _ = model(feats)
        loss = F.ctc_loss(
            log_probs.transpose(0, 1).cpu(), targets, lengths, target_lengths, blank=BLANK, zero_infinity=True
        )
        total_loss += loss.item()
        batches += 1
        offset = 0
        lp = log_probs.cpu().numpy()
        for b in range(lp.shape[0]):
            n = int(target_lengths[b])
            truth = targets[offset : offset + n].tolist()
            offset += n
            pred = greedy_decode(lp[b, : int(lengths[b])])
            edits += Levenshtein.distance(to_string(pred), to_string(truth))
            chars += max(n, 1)
    return total_loss / max(batches, 1), edits / max(chars, 1)


def main():
    args = parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = pick_device(args.device)

    sessions = load_sessions(args.data)
    if not sessions:
        raise SystemExit(f"No sessions found in {args.data}. Record some with record.py first.")
    train_sessions, val_sessions = split_sessions(sessions, args.val_fraction, args.seed)
    train_samples = build_samples(train_sessions)
    val_samples = build_samples(val_sessions)
    if not train_samples:
        train_samples, val_samples = val_samples, []
    if not train_samples:
        raise SystemExit(f"No usable samples in {args.data}.")
    if not val_samples:
        random.Random(args.seed).shuffle(train_samples)
        if len(train_samples) < 2:
            val_samples = list(train_samples)
        else:
            n_val = max(1, int(len(train_samples) * args.val_fraction))
            val_samples, train_samples = train_samples[:n_val], train_samples[n_val:]
    minutes = sum(float(s["timestamps"][-1] - s["timestamps"][0]) for s in train_samples) / 60
    print(
        f"{len(sessions)} sessions -> {len(train_samples)} train samples, {len(val_samples)} val samples "
        f"({minutes:.1f} min of training frames)"
    )

    if args.resume:
        model, _ = load_model(args.resume)
    else:
        model = TypingModel(FEATURE_DIM, VOCAB_SIZE, hidden=args.hidden, dropout=args.dropout)
        mean, std = feature_stats(train_samples)
        model.set_normalization(mean, std)
    model.to(device)

    train_set = TypingDataset(train_samples, augment_data=False, seed=args.seed)
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
    )
    val_loader = DataLoader(TypingDataset(val_samples), batch_size=args.batch_size, collate_fn=collate)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.epochs * max(len(train_loader), 1), pct_start=0.15
    )
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    best = (float("inf"), float("inf"))

    for epoch in range(1, args.epochs + 1):
        train_set.augment_data = not args.no_augment and (args.resume is not None or best[0] < args.augment_below_cer)
        model.train()
        start = time.time()
        running, steps = 0.0, 0
        for feats, lengths, targets, target_lengths in train_loader:
            feats = feats.to(device)
            log_probs, _ = model(feats)
            loss = F.ctc_loss(
                log_probs.transpose(0, 1).cpu(), targets, lengths, target_lengths, blank=BLANK, zero_infinity=True
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running += loss.item()
            steps += 1
        val_loss, cer = evaluate(model, val_loader, device)
        flag = "  aug" if train_set.augment_data else ""
        if (cer, val_loss) < best:
            best = (cer, val_loss)
            save_model(model, args.out, val_cer=cer, val_loss=val_loss, epoch=epoch)
            flag += "  saved"
        print(
            f"epoch {epoch:3d}  train {running / max(steps, 1):.3f}  val {val_loss:.3f}  "
            f"char error {cer * 100:5.1f}%  {time.time() - start:.1f}s{flag}"
        )
    print(f"Best char error rate {best[0] * 100:.1f}% -> {args.out}")


if __name__ == "__main__":
    main()

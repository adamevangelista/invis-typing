import argparse
import os
import random
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from invis_typing.decoder import Lexicon, LiveTranscriber, WordDecoder
from invis_typing.features import FeatureStream
from invis_typing.model import StreamingModel, load_model
from invis_typing.vocab import BLANK, char_to_id, id_to_char
from synth import HOME_COLS, THUMB_REST, UNIT, hand_skeleton, key_xy, schedule

TEXT = "the quikc brown fox jumps over 12 lazy dgos "


def simulate(text, seed=3, fps=30.0):
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    tokens = [char_to_id(c) for c in text]
    events, duration = schedule(tokens, rng, 0.26)
    n = int(duration * fps)
    times = np.arange(n) / fps
    landmarks = np.zeros((n, 2, 21, 3), dtype=np.float32)
    present = np.ones((n, 2), dtype=bool)
    pressing = np.zeros((n, 2, 5), dtype=np.float32)
    by_finger = {}
    for e in events:
        by_finger.setdefault((e[1], e[2]), []).append(e)
    for i, t in enumerate(times):
        for hand in range(2):
            tips, press = [], []
            for finger in range(5):
                home = key_xy(*THUMB_REST[hand]) if finger == 0 else key_xy(HOME_COLS[(hand, finger)], 0)
                dx = dy = p = 0.0
                near = [e for e in by_finger.get((hand, finger), []) if abs(t - e[0]) < 0.25]
                if near:
                    e = min(near, key=lambda e: abs(t - e[0]))
                    d = abs(t - e[0])
                    w = 1.0 if d < 0.05 else max(0.0, 1.0 - (d - 0.05) / 0.13)
                    dx, dy = e[3][0] * w, e[3][1] * w
                    p = float(np.exp(-(((t - e[0]) / 0.035) ** 2)))
                tips.append((home[0] + dx * UNIT, home[1] + dy * UNIT))
                press.append(p)
            lm = hand_skeleton(hand, tips, press)
            lm[:, :2] += 0.003 * np.sin(2 * np.pi * 0.15 * t + hand)
            lm += nrng.normal(0, 0.0012, size=lm.shape)
            landmarks[i, hand] = lm
            pressing[i, hand] = press
    return landmarks, present, times, pressing, events


def run_pipeline(landmarks, present, times, model_path=os.path.join(ROOT, "checkpoints", "model.pt")):
    torch.set_num_threads(2)
    model, _ = load_model(model_path)
    stream = StreamingModel(model)
    feats = FeatureStream()
    decoder = WordDecoder(Lexicon(50000))
    tr = LiveTranscriber(decoder)
    states = []
    raw_log = []
    corrections = []
    for i in range(len(times)):
        lp = stream.step(feats.push(landmarks[i], present[i], times[i]))
        pending_before = tr.pending()
        out = tr.push(lp)
        if out == "<space>" and pending_before:
            word = tr.committed.rstrip().split(" ")[-1]
            corrections.append((i, pending_before, word))
        if out and out not in ("<space>", "<bs>"):
            raw_log.append((i, out))
        elif out == "<space>":
            raw_log.append((i, "_"))
        top = int(np.argmax(lp))
        states.append(
            dict(
                committed=tr.committed,
                pending=tr.pending(),
                activity=1.0 - float(np.exp(lp[BLANK])),
                top=id_to_char(top) if top != BLANK else "",
                top_p=float(np.exp(lp[top])),
                alts=list(tr.alternatives),
            )
        )
    tr.flush()
    return states, raw_log, corrections, tr.text()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=os.path.join(ROOT, "checkpoints", "model.pt"))
    p.add_argument("--text", default=TEXT)
    p.add_argument("--seed", type=int, default=6)
    p.add_argument("--takes", type=int, default=1)
    args = p.parse_args()
    text = args.text if args.text.endswith(" ") else args.text + " "
    for take in range(args.takes):
        lm, pr, ts, pressing, events = simulate(text, seed=args.seed + take)
        states, raw_log, corrections, final = run_pipeline(lm, pr, ts, args.model)
        print(f"take {take + 1} (seed {args.seed + take})")
        print(f"  {len(ts)} frames, {ts[-1]:.1f}s")
        print("  typed:", repr(text))
        print("  raw  :", "".join(c for _, c in raw_log))
        print("  final:", repr(final))

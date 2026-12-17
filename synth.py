import argparse
import os
import random

import numpy as np

from invis_typing.data import save_session
from invis_typing.prompts import SENTENCES
from invis_typing.vocab import BACKSPACE, OTHER, SPACE, char_to_id

UNIT = 0.04
HOME_Y = 0.6
FINGER_LENGTH = 1.6
ROWS = {
    "1234567890": (-2, -0.5),
    "qwertyuiop": (-1, -0.25),
    "asdfghjkl": (0, 0.0),
    "zxcvbnm": (1, 0.5),
}
HOME_COLS = {(0, 4): 0, (0, 3): 1, (0, 2): 2, (0, 1): 3, (1, 1): 6, (1, 2): 7, (1, 3): 8, (1, 4): 9}
COL_TO_FINGER = {0: (0, 4), 1: (0, 3), 2: (0, 2), 3: (0, 1), 4: (0, 1), 5: (1, 1), 6: (1, 1), 7: (1, 2), 8: (1, 3), 9: (1, 4)}
THUMB_REST = {0: (4.0, 1.7), 1: (5.2, 1.7)}


def key_xy(col_x, row):
    return 0.5 + (col_x - 4.5) * UNIT, HOME_Y + row * UNIT


def key_action(token, rng):
    if token == SPACE:
        hand = rng.randrange(2)
        return hand, 0, (0.0, 0.0)
    if token == BACKSPACE:
        return 1, 4, (12.0 - 9.0, -2.0)
    if token == OTHER:
        return 1, 4, (2.5, 0.0)
    ch = "abcdefghijklmnopqrstuvwxyz0123456789"[token - 1]
    for keys, (row, shift) in ROWS.items():
        if ch in keys:
            col = keys.index(ch)
            hand, finger = COL_TO_FINGER[col]
            return hand, finger, (col + shift - HOME_COLS[(hand, finger)], float(row))
    raise ValueError(ch)


def hand_skeleton(hand, tips, press):
    lm = np.zeros((21, 3), dtype=np.float32)
    sign = -1.0 if hand == 0 else 1.0
    mcps = []
    for finger in range(1, 5):
        tip = np.array(tips[finger])
        spread = (finger - 2.5) * 0.15 * UNIT * (-sign)
        mcp = tip + np.array([spread, FINGER_LENGTH * UNIT])
        p = press[finger]
        tip_drawn = tip + (mcp - tip) * 0.14 * p
        base = 1 + 4 * finger
        lm[base, :2] = mcp
        lm[base + 1, :2] = mcp + (tip_drawn - mcp) * 0.45
        lm[base + 2, :2] = mcp + (tip_drawn - mcp) * 0.75
        lm[base + 3, :2] = tip_drawn
        lm[base + 1, 2] = -0.01
        lm[base + 2, 2] = -0.008 + 0.006 * p
        lm[base + 3, 2] = 0.0 + 0.02 * p
        mcps.append(mcp)
    mcps = np.array(mcps)
    wrist = mcps.mean(0) + np.array([sign * 0.3 * UNIT, 2.3 * UNIT])
    lm[0, :2] = wrist
    thumb_tip = np.array(tips[0])
    thumb_tip_drawn = thumb_tip + np.array([0.0, -0.3 * UNIT * press[0]])
    cmc = wrist + (mcps[0] - wrist) * 0.35 + np.array([-sign * 0.6 * UNIT, 0.0])
    lm[1, :2] = cmc
    lm[2, :2] = cmc + (thumb_tip_drawn - cmc) * 0.4
    lm[3, :2] = cmc + (thumb_tip_drawn - cmc) * 0.72
    lm[4, :2] = thumb_tip_drawn
    lm[4, 2] = 0.02 * press[0]
    return lm


def schedule(tokens, rng, base_interval):
    events = []
    t = 0.8
    for token in tokens:
        gap = base_interval * rng.uniform(0.6, 1.4)
        if token == SPACE:
            gap *= 1.2
        t += gap
        hand, finger, offset = key_action(token, rng)
        events.append((t, hand, finger, offset, token))
    return events, t + 0.8


def render(events, duration, rng, fps=30.0):
    n = int(duration * fps)
    times = np.arange(n) / fps + rng.uniform(-0.004, 0.004, size=n)
    times[0] = 0.0
    times = np.maximum.accumulate(times)
    landmarks = np.zeros((n, 2, 21, 3), dtype=np.float32)
    present = np.ones((n, 2), dtype=bool)
    angle = rng.uniform(-0.14, 0.14)
    scale = rng.uniform(0.85, 1.15)
    shift = np.array([rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05)])
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]) * scale
    drift_freq = rng.uniform(0.05, 0.2, size=(2, 2))
    drift_phase = rng.uniform(0, 2 * np.pi, size=(2, 2))
    by_finger = {}
    for e in events:
        by_finger.setdefault((e[1], e[2]), []).append(e)

    for i, t in enumerate(times):
        for hand in range(2):
            tips, press = [], []
            for finger in range(5):
                if finger == 0:
                    home = key_xy(*THUMB_REST[hand])
                else:
                    home = key_xy(HOME_COLS[(hand, finger)], 0)
                dx, dy, p = 0.0, 0.0, 0.0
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
            drift = 0.004 * np.sin(2 * np.pi * drift_freq[hand] * t + drift_phase[hand])
            lm[:, :2] += drift
            lm[:, :2] = (lm[:, :2] - 0.5) @ rot.T + 0.5 + shift
            lm += rng.normal(0, 0.0012, size=lm.shape)
            landmarks[i, hand] = lm
    lost = rng.random((n, 2)) < 0.01
    present &= ~lost
    landmarks[~present] = 0.0
    return landmarks, present, times


def random_text(rng, words):
    parts = []
    for _ in range(rng.randint(4, 9)):
        parts.append(str(rng.randint(0, 999)) if rng.random() < 0.1 else rng.choice(words))
    return " ".join(parts)


def keyboard_session(rng, words, seconds):
    tokens = []
    interval = rng.uniform(0.17, 0.3)
    while len(tokens) * interval < seconds:
        line = random_text(rng, words)
        for ch in line:
            tok = char_to_id(ch)
            if ch != " " and rng.random() < 0.03:
                tokens += [rng.choice(range(1, 27)), BACKSPACE]
            tokens.append(tok)
        tokens.append(OTHER)
    return tokens, interval


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data_synth")
    p.add_argument("--keyboard-sessions", type=int, default=60)
    p.add_argument("--table-sessions", type=int, default=40)
    p.add_argument("--seconds", type=float, default=25.0)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rng = random.Random(args.seed)
    nrng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)
    try:
        from wordfreq import top_n_list

        words = [w for w in top_n_list("en", 1500) if w.isascii() and w.isalpha()]
    except ImportError:
        words = sorted({w for s in SENTENCES for w in s.split() if w.isalpha()})

    for k in range(args.keyboard_sessions):
        tokens, interval = keyboard_session(rng, words, args.seconds)
        events, duration = schedule(tokens, rng, interval)
        lm, pr, ts = render(events, duration, nrng)
        save_session(
            os.path.join(args.out, f"keyboard_synth_{k:03d}.npz"),
            lm, pr, ts, [e[0] for e in events], [e[4] for e in events], "", "keyboard",
        )
    for k in range(args.table_sessions):
        prompt = rng.choice(SENTENCES)
        tokens = [char_to_id(c) for c in prompt]
        events, duration = schedule(tokens, rng, rng.uniform(0.17, 0.3))
        lm, pr, ts = render(events, duration, nrng)
        save_session(os.path.join(args.out, f"table_synth_{k:03d}.npz"), lm, pr, ts, [], [], prompt, "table")
    print(f"Wrote {args.keyboard_sessions + args.table_sessions} synthetic sessions to {args.out}")


if __name__ == "__main__":
    main()

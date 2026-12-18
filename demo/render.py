import argparse
import math
import os
import shutil
import subprocess
import sys

import cairocffi as cairo
import numpy as np

from simulate import ROOT, TEXT, run_pipeline, simulate
from synth import HOME_COLS, ROWS, THUMB_REST, UNIT, key_xy
from invis_typing.vocab import SPACE

W, H = 1280, 720
FPS = 30

BG = (0.067, 0.078, 0.094)
PANEL = (0.098, 0.11, 0.13)
MUTED = (0.52, 0.56, 0.62)
TEXT_C = (0.93, 0.94, 0.96)
ACCENT = (0.36, 0.85, 0.55)
HAND_C = [(0.36, 0.66, 1.0), (1.0, 0.64, 0.29)]
CONN = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
TIPS = [4, 8, 12, 16, 20]

SCALE = 1150.0
X0, Y0 = 0.56, 0.485
STAGE_TOP = 132


def to_px(x, y):
    return W / 2 + (x - X0) * SCALE, STAGE_TOP + (y - Y0) * SCALE


def keyboard_keys():
    keys = []
    for chars, (row, shift) in ROWS.items():
        for col, ch in enumerate(chars):
            keys.append((ch, col + shift, row, 1.0))
    keys.append((";", 9.0, 0, 1.0))
    keys.append(("⌫", 11.5, -2, 2.0))
    keys.append(("space", 5.0, 1.75, 5.0))
    return keys


def key_for_event(e):
    _, hand, finger, offset, token = e
    if token == SPACE:
        return "space"
    if finger == 0:
        return "space"
    col = HOME_COLS[(hand, finger)] + offset[0]
    row = offset[1]
    best, dist = None, 9e9
    for ch, kc, kr, kw in keyboard_keys():
        d = abs(kc - col) + abs(kr - row) * 3
        if d < dist:
            best, dist = ch, d
    return best


def rounded(ctx, x, y, w, h, r):
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()


def font(ctx, size, bold=False, mono=False):
    face = "DejaVu Sans Mono" if mono else "Inter"
    ctx.select_font_face(face, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(size)


def text(ctx, s, x, y, size, color, bold=False, mono=False, alpha=1.0, anchor="left"):
    font(ctx, size, bold, mono)
    ext = ctx.text_extents(s)
    if anchor == "right":
        x -= ext[4]
    elif anchor == "center":
        x -= ext[4] / 2
    ctx.set_source_rgba(*color, alpha)
    ctx.move_to(x, y)
    ctx.show_text(s)
    return ext[4]


def draw_keyboard(ctx, lit):
    u = UNIT * SCALE
    for ch, col, row, width in keyboard_keys():
        cx, cy = to_px(*key_xy(col, row))
        kw, kh = u * width - 6, u - 6
        glow = lit.get(ch, 0.0)
        rounded(ctx, cx - kw / 2, cy - kh / 2, kw, kh, 7)
        ctx.set_source_rgba(*ACCENT, 0.05 + 0.35 * glow)
        ctx.fill_preserve()
        ctx.set_source_rgba(1, 1, 1, 0.07 + 0.5 * glow)
        ctx.set_line_width(1.2)
        ctx.stroke()
        label = "" if ch == "space" else ch
        text(ctx, label, cx, cy + 5, 14, TEXT_C, alpha=0.16 + 0.8 * glow, anchor="center")


def draw_hands(ctx, lm, press):
    for hand in range(2):
        pts = [to_px(x, y) for x, y in lm[hand, :, :2]]
        color = HAND_C[hand]
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_width(4.5)
        ctx.set_source_rgba(*color, 0.85)
        for a, b in CONN:
            ctx.move_to(*pts[a])
            ctx.line_to(*pts[b])
        ctx.stroke()
        for i, (x, y) in enumerate(pts):
            ctx.arc(x, y, 4.5 if i not in TIPS else 6.5, 0, 2 * math.pi)
            ctx.set_source_rgb(*color)
            ctx.fill()
        for f, tip in enumerate(TIPS):
            p = press[hand, f]
            if p > 0.05:
                x, y = pts[tip]
                ctx.arc(x, y, 10 + 16 * p, 0, 2 * math.pi)
                ctx.set_source_rgba(*ACCENT, 0.55 * p)
                ctx.set_line_width(3)
                ctx.stroke()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=os.path.join(ROOT, "checkpoints", "model.pt"))
    p.add_argument("--out", default=os.path.join(ROOT, "demo", "invis-typing-demo.mp4"))
    p.add_argument("--text", default=TEXT)
    p.add_argument("--seed", type=int, default=6)
    p.add_argument("--hold", type=float, default=2.0)
    args = p.parse_args()
    if shutil.which("ffmpeg") is None:
        sys.exit("render.py needs ffmpeg on your PATH (macOS: brew install ffmpeg)")
    if not os.path.exists(args.model):
        sys.exit(f"No model at {args.model}. Train one first: python synth.py, then python train.py --data data_synth")
    text_typed = args.text if args.text.endswith(" ") else args.text + " "
    lm, pr, ts, pressing, events = simulate(text_typed, seed=args.seed)
    states, raw_log, corrections, final = run_pipeline(lm, pr, ts, args.model)
    hold = int(args.hold * FPS)
    print("final:", repr(final))
    event_keys = [(e[0], key_for_event(e)) for e in events]
    char_times = [e[0] for e in events]
    n = len(ts)
    total = n + hold

    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{W}x{H}",
         "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", args.out],
        stdin=subprocess.PIPE,
    )
    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    ctx = cairo.Context(surface)

    for k in range(total):
        i = min(k, n - 1)
        t = ts[i] if k < n else ts[-1] + (k - n + 1) / FPS
        st = states[i]

        ctx.set_source_rgb(*BG)
        ctx.paint()

        text(ctx, "invis-typing", 32, 44, 24, TEXT_C, bold=True)
        text(ctx, "simulated hands  ·  real model, live decoder and word correction", W - 32, 44, 15, MUTED,
             anchor="right")

        typed_n = sum(1 for ct in char_times if ct <= t)
        x = 32
        x += text(ctx, "hands are tapping:  ", x, 84, 14, MUTED)
        x += text(ctx, text_typed[:typed_n].replace(" ", "·"), x, 84, 14, TEXT_C, mono=True)
        text(ctx, text_typed[typed_n:].replace(" ", "·"), x, 84, 14, MUTED, mono=True, alpha=0.45)
        text(ctx, "faint keys = imaginary keyboard for you; the model only sees hand joints", 32, 106, 13, MUTED,
             alpha=0.8)

        lit = {}
        for et, key in event_keys:
            d = t - et
            if -0.03 <= d < 0.5:
                lit[key] = max(lit.get(key, 0.0), math.exp(-max(d, 0) / 0.14))
        draw_keyboard(ctx, lit)
        draw_hands(ctx, lm[i], pressing[i])

        top = 462
        rounded(ctx, 24, top, W - 48, H - top - 20, 14)
        ctx.set_source_rgb(*PANEL)
        ctx.fill()

        text(ctx, "MODEL OUTPUT  ·  raw keys, frame by frame", 48, top + 28, 12, MUTED, bold=True)
        shown = [(f, c) for f, c in raw_log if f <= i]
        cx = 48
        visible = shown[-34:]
        for f, c in visible:
            age = i - f
            pop = math.exp(-age / 6.0)
            label = "␣" if c == "_" else c
            wbox = 28
            rounded(ctx, cx, top + 40, wbox, 34, 6)
            ctx.set_source_rgba(*(ACCENT if pop > 0.1 else (1, 1, 1)), 0.10 + 0.5 * pop)
            ctx.fill()
            text(ctx, label, cx + wbox / 2, top + 63, 17, TEXT_C, mono=True, anchor="center")
            cx += wbox + 5

        text(ctx, "CORRECTED TEXT  ·  dictionary + word frequency", 48, top + 104, 12, MUTED, bold=True)
        committed = st["committed"] if k < n else final
        pending = st["pending"] if k < n else ""
        x = 48
        x += text(ctx, committed, x, top + 142, 30, TEXT_C)
        x += text(ctx, pending, x, top + 142, 30, MUTED)
        if (k // 15) % 2 == 0:
            ctx.rectangle(x + 3, top + 116, 2.5, 32)
            ctx.set_source_rgba(*ACCENT, 0.9)
            ctx.fill()

        for f, raw, word in corrections:
            age = i - f if k < n else 99
            if raw != word and 0 <= age < 50:
                alpha = min(1.0, (50 - age) / 12)
                label = f"{raw}  →  {word}"
                font(ctx, 18, bold=True)
                wlab = ctx.text_extents(label)[4] + 32
                rounded(ctx, W - 48 - wlab, top + 98, wlab, 40, 20)
                ctx.set_source_rgba(*ACCENT, 0.18 * alpha)
                ctx.fill()
                text(ctx, label, W - 48 - wlab / 2, top + 124, 18, ACCENT, bold=True, alpha=alpha, anchor="center")

        text(ctx, "tap signal (model's confidence that a key was pressed)", 48, top + 180, 12, MUTED, bold=True)
        gx0, gx1, gy = 48, W - 48, top + 190
        gh = 160 - 120
        hist = [states[j]["activity"] for j in range(max(0, i - 150), i + 1)]
        ctx.set_source_rgba(1, 1, 1, 0.06)
        ctx.rectangle(gx0, gy, gx1 - gx0, gh)
        ctx.fill()
        if len(hist) > 1:
            step = (gx1 - gx0) / 150
            start = gx1 - step * (len(hist) - 1)
            ctx.move_to(start, gy + gh)
            for j, a in enumerate(hist):
                ctx.line_to(start + j * step, gy + gh - a * gh)
            ctx.line_to(gx1, gy + gh)
            ctx.close_path()
            ctx.set_source_rgba(*ACCENT, 0.35)
            ctx.fill_preserve()
            ctx.set_source_rgba(*ACCENT, 0.9)
            ctx.set_line_width(1.5)
            ctx.stroke()

        if k >= n:
            fade = min(1.0, (k - n) / 15)
            text(ctx, "done", W - 48, top + 28, 13, ACCENT, bold=True, alpha=fade, anchor="right")

        surface.flush()
        proc.stdin.write(bytes(surface.get_data()))
    proc.stdin.close()
    proc.wait()
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

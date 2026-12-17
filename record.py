import argparse
import os
import time

import cv2

from invis_typing.data import save_session
from invis_typing.prompts import prompt_stream
from invis_typing.tracker import (
    KEY_ENTER,
    KEY_ESC,
    KEY_TAB,
    FrameSource,
    HandTracker,
    draw_hands,
    draw_text_block,
    normalize_key,
)
from invis_typing.vocab import BACKSPACE, OTHER, SPACE, id_to_char, keycode_to_id

NEXT_PROMPT = (ord("n"), ord("N"))
AUTOREPEAT_SECONDS = 0.06


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["keyboard", "table"], default="keyboard")
    p.add_argument("--camera", default="0")
    p.add_argument("--out", default="data")
    p.add_argument("--prompts", default=None)
    p.add_argument("--rotate", type=int, default=0)
    p.add_argument("--flip", action="store_true")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--no-video", action="store_true")
    return p.parse_args()


class Recorder:
    def __init__(self, args, source):
        self.args = args
        self.source = source
        self.recording = False
        self.writer = None
        self.saved = 0
        self.saved_seconds = 0.0
        self.prompts = prompt_stream(args.prompts)
        self.prompt = next(self.prompts)
        self.shown_prompts = []
        self.typed = ""

    def _new_name(self):
        base = f"{self.args.mode}_{time.strftime('%Y%m%d_%H%M%S')}"
        name, i = base, 1
        while any(os.path.exists(os.path.join(self.args.out, name + ext)) for ext in (".npz", ".mp4")):
            name = f"{base}_{i}"
            i += 1
        return name

    def start(self, frame, fps=30.0):
        self.recording = True
        self.landmarks, self.present, self.timestamps = [], [], []
        self.key_times, self.key_ids = [], []
        self.typed = ""
        self.shown_prompts = [self.prompt]
        self.name = self._new_name()
        self.writer = None
        if not self.args.no_video:
            h, w = frame.shape[:2]
            path = os.path.join(self.args.out, self.name + ".mp4")
            fps = float(min(max(round(fps), 5), 60)) if fps else 30.0
            self.writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            if not self.writer.isOpened():
                print(f"Warning: could not open video writer for {path}; recording landmarks only")
                self.writer = None

    def add_frame(self, frame, landmarks, present, t):
        self.landmarks.append(landmarks)
        self.present.append(present)
        self.timestamps.append(t)
        if self.writer is not None:
            self.writer.write(frame)

    def add_key(self, code, t):
        if code == KEY_ENTER:
            self.key_times.append(t)
            self.key_ids.append(OTHER)
            self.prompt = next(self.prompts)
            self.shown_prompts.append(self.prompt)
            self.typed = ""
            return
        token = keycode_to_id(code)
        if self.key_ids and self.key_ids[-1] == token and t - self.key_times[-1] < AUTOREPEAT_SECONDS:
            return
        self.key_times.append(t)
        self.key_ids.append(token)
        if token == BACKSPACE:
            self.typed = self.typed[:-1]
        elif token == SPACE:
            self.typed += " "
        else:
            self.typed += id_to_char(token) or "?"

    def _close_writer(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None

    def discard(self, reason=""):
        self._close_writer()
        video = os.path.join(self.args.out, self.name + ".mp4")
        if os.path.exists(video):
            os.remove(video)
        self.recording = False
        print("Discarded take" + (f" ({reason})" if reason else ""))

    def stop_and_save(self):
        self._close_writer()
        self.recording = False
        mode = self.args.mode
        enough_frames = len(self.timestamps) > 15
        if not enough_frames:
            self.discard("too short")
            return
        if mode == "keyboard" and not self.key_ids:
            self.discard("no keys typed")
            return
        prompt = " | ".join(self.shown_prompts) if mode == "keyboard" else self.prompt
        path = os.path.join(self.args.out, self.name + ".npz")
        save_session(
            path, self.landmarks, self.present, self.timestamps, self.key_times, self.key_ids, prompt, mode
        )
        duration = self.timestamps[-1] - self.timestamps[0]
        self.saved += 1
        self.saved_seconds += duration
        print(f"Saved {path} ({duration:.1f}s, {len(self.key_ids)} keys)")
        self.prompt = next(self.prompts)


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    source = FrameSource(args.camera, args.width, args.height, args.rotate, args.flip)
    tracker = HandTracker()
    rec = Recorder(args, source)
    window = "invis-typing recorder"
    fps, last_t = 0.0, None

    try:
        while True:
            frame, t = source.read()
            if frame is None:
                break
            if last_t is not None and t > last_t:
                fps = 0.9 * fps + 0.1 * (1.0 / (t - last_t)) if fps else 1.0 / (t - last_t)
            last_t = t

            landmarks, present = tracker.process(frame, t)
            if rec.recording:
                rec.add_frame(frame, landmarks, present, t)

            display = draw_hands(frame.copy(), landmarks, present)
            status = "REC" if rec.recording else "idle"
            lines = [
                f"mode: {args.mode}   {status}   {fps:4.1f} fps   hands: {int(present.sum())}/2",
                f"saved: {rec.saved} takes, {rec.saved_seconds / 60:.1f} min",
                f"prompt: {rec.prompt}",
            ]
            if args.mode == "keyboard":
                lines.append(f"typed:  {rec.typed}")
            lines.append("Tab start/stop+save   Esc discard/quit   n next prompt (idle)")
            if args.mode == "keyboard":
                lines.append("Enter = next prompt while recording")
            color = (80, 80, 255) if rec.recording else (255, 255, 255)
            draw_text_block(display, lines, color=color)
            cv2.imshow(window, display)

            quit_now = False
            for _ in range(4):
                raw = cv2.waitKeyEx(1)
                if raw == -1:
                    break
                key_time = source.now()
                code = normalize_key(raw)
                if code is None:
                    continue
                if code == KEY_ESC:
                    if rec.recording:
                        rec.discard()
                    else:
                        quit_now = True
                    break
                if code == KEY_TAB:
                    if rec.recording:
                        rec.stop_and_save()
                    else:
                        rec.start(frame, fps)
                        rec.add_frame(frame, landmarks, present, t)
                    continue
                if rec.recording and args.mode == "keyboard":
                    rec.add_key(code, key_time)
                elif not rec.recording and code in NEXT_PROMPT:
                    rec.prompt = next(rec.prompts)
            if quit_now:
                break
    except KeyboardInterrupt:
        pass

    if rec.recording:
        rec.stop_and_save()
    tracker.close()
    source.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

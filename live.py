import argparse
import os
import shutil
import sys

import cv2
import numpy as np

from invis_typing.decoder import ContextLM, Lexicon, LiveTranscriber, WordDecoder
from invis_typing.features import FEATURE_DIM, FeatureStream
from invis_typing.model import StreamingModel, load_model
from invis_typing.tracker import KEY_ESC, FrameSource, HandTracker, draw_hands, draw_text_block, poll_key
from invis_typing.vocab import BLANK, VOCAB_SIZE


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="checkpoints/model.pt")
    p.add_argument("--camera", default="0")
    p.add_argument("--video", default=None)
    p.add_argument("--rotate", type=int, default=0)
    p.add_argument("--flip", action="store_true")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--lexicon-size", type=int, default=50000)
    p.add_argument("--lm-weight", type=float, default=0.5)
    p.add_argument("--context-lm", default=None)
    p.add_argument("--no-window", action="store_true")
    return p.parse_args()


def wrap(text, width=60):
    lines, line = [], ""
    for word in text.split(" "):
        if len(line) + len(word) + 1 > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}" if line else word
    lines.append(line)
    return lines[-4:]


class StatusLine:
    def __init__(self, stream=sys.stdout):
        self.stream = stream
        self.tty = stream.isatty()
        self.shown = 0

    def update(self, text):
        if not self.tty:
            return
        width = max(shutil.get_terminal_size((80, 24)).columns - 1, 10)
        text = text[-width:]
        self.stream.write("\r" + text + " " * max(self.shown - len(text), 0))
        self.stream.flush()
        self.shown = len(text)

    def finish(self, text):
        if self.tty:
            self.stream.write("\r" + " " * self.shown + "\r")
        self.stream.write(text + "\n")
        self.stream.flush()
        self.shown = 0


def load_checked(path):
    if not os.path.exists(path):
        sys.exit(f"Model checkpoint not found: {path} (train one with train.py or pass --model)")
    model, checkpoint = load_model(path)
    config = checkpoint["config"]
    if config["input_dim"] != FEATURE_DIM or config["vocab_size"] != VOCAB_SIZE:
        sys.exit(
            f"{path} expects {config['input_dim']} features / {config['vocab_size']} tokens, "
            f"but this code produces {FEATURE_DIM} / {VOCAB_SIZE}; retrain the model"
        )
    return model, checkpoint


def main():
    args = parse_args()
    model, checkpoint = load_checked(args.model)
    if "val_cer" in checkpoint:
        print(f"Loaded {args.model} (validation char error {checkpoint['val_cer'] * 100:.1f}%)", file=sys.stderr)
    stream_model = StreamingModel(model)
    context_lm = None
    if args.context_lm:
        try:
            context_lm = ContextLM(args.context_lm)
        except ImportError:
            sys.exit("--context-lm needs the transformers package: pip install transformers")
        except (OSError, ValueError) as e:
            sys.exit(f"Could not load language model {args.context_lm!r}: {e}")
    decoder = WordDecoder(Lexicon(args.lexicon_size), lm_weight=args.lm_weight, context_lm=context_lm)
    transcriber = LiveTranscriber(decoder)
    features = FeatureStream()

    source = FrameSource(args.video or args.camera, args.width, args.height, args.rotate, args.flip)
    tracker = HandTracker()
    window = "invis-typing"
    show = not args.no_window
    status = StatusLine()
    fps, last_t = 0.0, None
    last_printed = None

    try:
        while True:
            frame, t = source.read()
            if frame is None:
                break
            if last_t is not None and t > last_t:
                fps = 0.9 * fps + 0.1 * (1.0 / (t - last_t)) if fps else 1.0 / (t - last_t)
            last_t = t

            landmarks, present = tracker.process(frame, t)
            log_probs = stream_model.step(features.push(landmarks, present, t))
            transcriber.push(log_probs)

            text = transcriber.text()
            if text != last_printed:
                status.update(text)
                last_printed = text

            if show:
                activity = 1.0 - float(np.exp(log_probs[BLANK]))
                display = draw_hands(frame.copy(), landmarks, present)
                h, w = display.shape[:2]
                bar = int(activity * 200)
                cv2.rectangle(display, (16, h - 30), (16 + bar, h - 16), (80, 220, 80), -1)
                lines = [f"{fps:4.1f} fps   hands {int(present.sum())}/2   Esc quit   c clear"]
                lines += wrap(transcriber.committed + "[" + transcriber.pending() + "]")
                if transcriber.alternatives:
                    lines.append("alternatives: " + ", ".join(transcriber.alternatives))
                draw_text_block(display, lines)
                cv2.imshow(window, display)
                code = poll_key(1)
                if code == KEY_ESC:
                    break
                if code in (ord("c"), ord("C")):
                    transcriber.reset()
    except KeyboardInterrupt:
        pass

    transcriber.flush()
    status.finish(transcriber.text())
    tracker.close()
    source.release()
    if show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

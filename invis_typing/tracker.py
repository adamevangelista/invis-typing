import os
import sys
import time
import urllib.request

import cv2
import numpy as np

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "hand_landmarker.task"
)
MIN_MODEL_BYTES = 100_000

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]
FINGERTIPS = [4, 8, 12, 16, 20]
HAND_COLORS = [(255, 160, 60), (60, 200, 255)]

ROTATIONS = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}

KEY_BACKSPACE = 8
KEY_TAB = 9
KEY_ENTER = 13
KEY_ESC = 27

GTK_KEYS = {0xFF08: KEY_BACKSPACE, 0xFF09: KEY_TAB, 0xFF0D: KEY_ENTER, 0xFF8D: KEY_ENTER, 0xFF1B: KEY_ESC, 0xFF80: 32}
GTK_KEYS.update({0xFFB0 + i: ord("0") + i for i in range(10)})
QT_KEYS = {0x01000000: KEY_ESC, 0x01000001: KEY_TAB, 0x01000003: KEY_BACKSPACE, 0x01000004: KEY_ENTER, 0x01000005: KEY_ENTER}
ASCII_ALIASES = {10: KEY_ENTER, 3: KEY_ENTER, 127: KEY_BACKSPACE}


def normalize_key(code):
    if code is None or code < 0:
        return None
    if code >> 16 == 0x0100:
        return QT_KEYS.get(code)
    low = code & 0xFFFF
    if low >= 0xFF00:
        return GTK_KEYS.get(low)
    if low >= 0x100:
        return None
    low = ASCII_ALIASES.get(low, low)
    if low in (KEY_BACKSPACE, KEY_TAB, KEY_ENTER, KEY_ESC) or 32 <= low < 127 or low >= 160:
        return low
    return None


def poll_key(delay=1):
    return normalize_key(cv2.waitKeyEx(delay))


def ensure_hand_model(path=DEFAULT_MODEL_PATH):
    if os.path.exists(path) and os.path.getsize(path) >= MIN_MODEL_BYTES:
        return path
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    print(f"Downloading hand landmark model to {path}", file=sys.stderr)
    tmp = path + ".part"
    try:
        urllib.request.urlretrieve(MODEL_URL, tmp)
        if os.path.getsize(tmp) < MIN_MODEL_BYTES:
            raise OSError(f"downloaded file is only {os.path.getsize(tmp)} bytes")
        os.replace(tmp, path)
    except (OSError, ValueError) as e:
        if os.path.exists(tmp):
            os.remove(tmp)
        hint = ""
        if "CERTIFICATE_VERIFY_FAILED" in str(e) and sys.platform == "darwin":
            hint = "\nOn macOS with the python.org installer, run 'Install Certificates.command' from the Python folder."
        raise RuntimeError(
            f"Could not download the MediaPipe hand model ({e}).{hint}\n"
            f"Download it manually from\n  {MODEL_URL}\nand save it as\n  {path}"
        ) from e
    return path


class FrameSource:
    def __init__(self, source=0, width=1280, height=720, rotate=0, flip=False, read_retries=60):
        if rotate not in (0, 90, 180, 270):
            raise ValueError("rotate must be 0, 90, 180 or 270")
        if isinstance(source, str):
            source = source.strip()
            self.is_file = not source.lstrip("-").isdigit()
        else:
            self.is_file = False
        if self.is_file and "://" not in source and not os.path.exists(source):
            raise RuntimeError(f"Video file not found: {source}")
        self.cap = cv2.VideoCapture(source if self.is_file else int(source))
        if not self.cap.isOpened():
            hint = ""
            if not self.is_file:
                hint = " (try another --camera index"
                if sys.platform == "darwin":
                    hint += "; on macOS allow camera access for your terminal in System Settings > Privacy & Security > Camera"
                hint += ")"
            raise RuntimeError(f"Could not open video source {source!r}{hint}")
        if not self.is_file:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.rotate = rotate
        self.flip = flip
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.file_fps = fps if fps and 1.0 <= fps <= 1000.0 else 30.0
        self.read_retries = 0 if self.is_file else read_retries
        self.frame_index = 0
        self.last_t = 0.0
        self.t0 = time.monotonic()

    def now(self):
        if self.is_file:
            return self.last_t
        return time.monotonic() - self.t0

    def _grab(self):
        ok, frame = self.cap.read()
        tries = 0
        while not ok and tries < self.read_retries:
            time.sleep(0.05)
            ok, frame = self.cap.read()
            tries += 1
        return frame if ok else None

    def read(self):
        frame = self._grab()
        if frame is None:
            return None, None
        if self.rotate:
            frame = cv2.rotate(frame, ROTATIONS[self.rotate])
        if self.flip:
            frame = cv2.flip(frame, 1)
        t = self.frame_index / self.file_fps if self.is_file else self.now()
        self.frame_index += 1
        self.last_t = t
        return frame, t

    def release(self):
        self.cap.release()


class HandTracker:
    def __init__(self, model_path=None, min_confidence=0.5):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self.mp = mp
        path = ensure_hand_model(model_path or DEFAULT_MODEL_PATH)
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=path),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=min_confidence,
            min_hand_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
        )
        try:
            self.landmarker = vision.HandLandmarker.create_from_options(options)
        except (RuntimeError, ValueError) as e:
            raise RuntimeError(f"Could not load hand model {path} ({e}). Delete it to re-download.") from e
        self.prev_wrists = [None, None]
        self.last_ts = -1

    def process(self, frame_bgr, t):
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        ts = max(int(round(t * 1000)), self.last_ts + 1)
        self.last_ts = ts
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect_for_video(image, ts)
        hands = [np.array([[p.x, p.y, p.z] for p in hand], dtype=np.float32) for hand in result.hand_landmarks]
        landmarks, present = self.assign(hands)
        h, w = frame_bgr.shape[:2]
        aspect = w / h
        landmarks[:, :, 0] *= aspect
        landmarks[:, :, 2] *= aspect
        return landmarks, present

    def assign(self, hands):
        landmarks = np.zeros((2, 21, 3), dtype=np.float32)
        present = np.zeros(2, dtype=bool)
        for slot, hand in self._assign(hands):
            landmarks[slot] = hand
            present[slot] = True
            self.prev_wrists[slot] = hand[0, :2].copy()
        return landmarks, present

    def _assign(self, hands):
        if len(hands) >= 2:
            left, right = sorted(hands[:2], key=lambda h: h[0, 0])
            return [(0, left), (1, right)]
        if len(hands) == 1:
            hand = hands[0]
            wrist = hand[0, :2]
            known = [s for s in (0, 1) if self.prev_wrists[s] is not None]
            if len(known) == 2:
                slot = int(np.argmin([np.linalg.norm(wrist - p) for p in self.prev_wrists]))
            elif len(known) == 1:
                k = known[0]
                prev = self.prev_wrists[k]
                if np.linalg.norm(wrist - prev) < 0.15:
                    slot = k
                else:
                    slot = 0 if wrist[0] < prev[0] else 1
            else:
                slot = 0 if wrist[0] < 0.5 else 1
            return [(slot, hand)]
        return []

    def close(self):
        self.landmarker.close()


def draw_hands(frame, landmarks, present):
    h, w = frame.shape[:2]
    for slot in range(2):
        if not present[slot]:
            continue
        pts = [(int(x), int(y)) for x, y in landmarks[slot, :, :2] * h]
        color = HAND_COLORS[slot]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], color, 2, cv2.LINE_AA)
        for i in FINGERTIPS:
            cv2.circle(frame, pts[i], 6, color, -1, cv2.LINE_AA)
    return frame


def draw_text_block(frame, lines, origin=(16, 32), scale=0.7, color=(255, 255, 255)):
    x, y = origin
    for line in lines:
        cv2.putText(frame, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
        y += int(34 * scale / 0.7)
    return frame

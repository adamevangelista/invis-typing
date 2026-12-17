import numpy as np

FINGERTIPS = [4, 8, 12, 16, 20]
FINGER_BASES = [2, 5, 9, 13, 17]
PER_HAND_DIM = 63 + 63 + 2 + 2 + 5 + 5 + 1
FEATURE_DIM = 2 * PER_HAND_DIM


def compute_features(landmarks, present, timestamps):
    landmarks = np.asarray(landmarks, dtype=np.float32)
    present = np.asarray(present, dtype=bool)
    t = np.asarray(timestamps, dtype=np.float64)
    T = landmarks.shape[0]
    if T == 0:
        return np.zeros((0, FEATURE_DIM), dtype=np.float32)

    scale = np.linalg.norm(landmarks[:, :, 9, :2] - landmarks[:, :, 0, :2], axis=-1)
    scale = np.maximum(scale, 1e-3)
    wrist = landmarks[:, :, :1, :]
    rel = (landmarks - wrist) / scale[:, :, None, None]
    flex = np.linalg.norm(
        landmarks[:, :, FINGERTIPS, :2] - landmarks[:, :, FINGER_BASES, :2], axis=-1
    ) / scale[:, :, None]
    pos = landmarks[:, :, 0, :2] * 2.0 - 1.0

    dt = np.empty(T, dtype=np.float32)
    dt[0] = 1.0 / 30.0
    if T > 1:
        dt[1:] = np.clip(np.diff(t), 1.0 / 240.0, 0.25)
    both = np.zeros_like(present)
    both[1:] = present[1:] & present[:-1]

    def velocity(x):
        v = np.zeros_like(x)
        shape = (-1,) + (1,) * (x.ndim - 1)
        v[1:] = (x[1:] - x[:-1]) / dt[1:].reshape(shape)
        mask = both.reshape(both.shape + (1,) * (x.ndim - 2))
        return np.where(mask, v, 0.0).astype(np.float32)

    parts = [
        rel.reshape(T, 2, -1),
        velocity(rel).reshape(T, 2, -1),
        pos,
        velocity(pos),
        flex,
        velocity(flex),
    ]
    feats = np.concatenate(parts, axis=-1)
    feats = np.where(present[:, :, None], feats, 0.0)
    feats = np.concatenate([feats, present[:, :, None].astype(np.float32)], axis=-1)
    return feats.reshape(T, FEATURE_DIM).astype(np.float32)


class FeatureStream:
    def __init__(self):
        self.prev = None

    def reset(self):
        self.prev = None

    def push(self, landmarks, present, t):
        landmarks = np.asarray(landmarks, dtype=np.float32)
        present = np.asarray(present, dtype=bool)
        t = float(t)
        if self.prev is None:
            feats = compute_features(landmarks[None], present[None], [t])
        else:
            pl, pp, pt = self.prev
            feats = compute_features(np.stack([pl, landmarks]), np.stack([pp, present]), [pt, t])
        self.prev = (np.array(landmarks, copy=True), np.array(present, copy=True), t)
        return feats[-1]

import glob
import os

import numpy as np
import torch
from torch.utils.data import Dataset

from .features import compute_features
from .vocab import text_to_ids


def save_session(path, landmarks, present, timestamps, key_times, key_ids, prompt, mode):
    timestamps = np.asarray(timestamps, dtype=np.float64)
    fps = (len(timestamps) - 1) / max(timestamps[-1] - timestamps[0], 1e-6) if len(timestamps) > 1 else 0.0
    np.savez_compressed(
        path,
        landmarks=np.asarray(landmarks, dtype=np.float32),
        present=np.asarray(present, dtype=bool),
        timestamps=timestamps,
        key_times=np.asarray(key_times, dtype=np.float64),
        key_ids=np.asarray(key_ids, dtype=np.int64),
        prompt=np.array(prompt),
        mode=np.array(mode),
        fps=np.array(fps),
    )


def load_session(path):
    with np.load(path, allow_pickle=False) as d:
        return {
            "path": path,
            "landmarks": d["landmarks"],
            "present": d["present"],
            "timestamps": d["timestamps"],
            "key_times": d["key_times"],
            "key_ids": d["key_ids"],
            "prompt": str(d["prompt"]),
            "mode": str(d["mode"]),
            "fps": float(d["fps"]),
        }


def load_sessions(data_dir):
    paths = sorted(glob.glob(os.path.join(data_dir, "**", "*.npz"), recursive=True))
    return [load_session(p) for p in paths]


def _slice(session, start, end, target):
    return {
        "landmarks": session["landmarks"][start:end],
        "present": session["present"][start:end],
        "timestamps": session["timestamps"][start:end],
        "target": np.asarray(target, dtype=np.int64),
        "source": session["path"],
    }


def ctc_min_frames(target):
    target = np.asarray(target)
    if len(target) == 0:
        return 0
    return int(len(target) + np.count_nonzero(target[1:] == target[:-1]))


def keyboard_samples(session, min_seconds=3.0, max_seconds=8.0, lead=0.6, tail=0.4):
    times = np.asarray(session["key_times"], dtype=np.float64)
    ids = np.asarray(session["key_ids"], dtype=np.int64)
    ts = np.asarray(session["timestamps"], dtype=np.float64)
    if len(times) == 0 or len(ts) == 0:
        return []
    order = np.argsort(times, kind="stable")
    times, ids = times[order], ids[order]
    n = len(times)
    samples = []
    i = 0
    while i < n:
        start_time = times[i]
        j = i
        while j + 1 < n and times[j + 1] - start_time <= max_seconds:
            j += 1
        if j + 1 < n:
            window = [k for k in range(i, j + 1) if times[k] - start_time >= min_seconds] or list(range(i, j + 1))
            roomy = [k for k in window if times[-1] - times[k + 1] >= min_seconds]
            j = max(roomy or window, key=lambda k: times[k + 1] - times[k])
        prev_gap = times[i] - times[i - 1] if i > 0 else lead * 2
        next_gap = times[j + 1] - times[j] if j + 1 < n else tail * 2
        begin = times[i] - min(lead, prev_gap / 2)
        finish = times[j] + min(tail, next_gap / 2)
        a = int(np.searchsorted(ts, begin))
        b = int(np.searchsorted(ts, finish))
        target = ids[i : j + 1]
        if b - a >= max(ctc_min_frames(target), 1):
            samples.append(_slice(session, a, b, target))
        i = j + 1
    return samples


def table_samples(session):
    target = text_to_ids(session["prompt"].strip())
    if not target or len(session["timestamps"]) < ctc_min_frames(target):
        return []
    return [_slice(session, 0, len(session["timestamps"]), target)]


def build_samples(sessions, **kwargs):
    samples = []
    for s in sessions:
        if s["mode"] == "keyboard":
            samples.extend(keyboard_samples(s, **kwargs))
        else:
            samples.extend(table_samples(s))
    return samples


def augment(landmarks, present, timestamps, rng, min_frames=0):
    lm = landmarks.copy()
    pr = present.copy()
    ts = timestamps.copy()
    angle = rng.uniform(-0.17, 0.17)
    scale = rng.uniform(0.88, 1.12)
    shift = rng.uniform(-0.06, 0.06, size=2)
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32) * scale
    xy = (lm[..., :2] - 0.5) @ rot.T + 0.5 + shift
    lm[..., :2] = xy
    lm[..., 2] *= scale
    lm += rng.normal(0.0, 0.0015, size=lm.shape).astype(np.float32)
    drop = rng.random(pr.shape) < rng.uniform(0.0, 0.04)
    pr &= ~drop
    lm[~pr] = 0.0
    ts = ts * rng.uniform(0.92, 1.08)
    if len(ts) > 10 and rng.random() < 0.5:
        keep = rng.random(len(ts)) > rng.uniform(0.0, 0.08)
        keep[0] = True
        if keep.sum() >= min_frames:
            lm, pr, ts = lm[keep], pr[keep], ts[keep]
    return lm, pr, ts


class TypingDataset(Dataset):
    def __init__(self, samples, augment_data=False, seed=0):
        self.samples = samples
        self.augment_data = augment_data
        self.rng = np.random.default_rng(seed)
        self.cache = {}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        if self.augment_data:
            lm, pr, ts = augment(
                s["landmarks"], s["present"], s["timestamps"], self.rng, min_frames=ctc_min_frames(s["target"])
            )
            feats = compute_features(lm, pr, ts)
        else:
            if idx not in self.cache:
                self.cache[idx] = compute_features(s["landmarks"], s["present"], s["timestamps"])
            feats = self.cache[idx]
        return torch.from_numpy(feats), torch.from_numpy(s["target"])


def collate(batch):
    feats, targets = zip(*batch)
    lengths = torch.tensor([f.shape[0] for f in feats], dtype=torch.long)
    padded = torch.nn.utils.rnn.pad_sequence(feats, batch_first=True)
    target_lengths = torch.tensor([t.shape[0] for t in targets], dtype=torch.long)
    return padded, lengths, torch.cat(targets), target_lengths


def feature_stats(samples):
    if not samples:
        raise ValueError("feature_stats needs at least one sample")
    total, total_sq, count = None, None, 0
    for s in samples:
        f = compute_features(s["landmarks"], s["present"], s["timestamps"]).astype(np.float64)
        total = f.sum(0) if total is None else total + f.sum(0)
        total_sq = (f**2).sum(0) if total_sq is None else total_sq + (f**2).sum(0)
        count += f.shape[0]
    mean = total / count
    std = np.sqrt(np.maximum(total_sq / count - mean**2, 0.0))
    return mean.astype(np.float32), np.maximum(std, 1e-3).astype(np.float32)

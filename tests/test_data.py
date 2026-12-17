import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from invis_typing.data import (
    augment,
    build_samples,
    collate,
    ctc_min_frames,
    keyboard_samples,
    load_session,
    save_session,
    table_samples,
    TypingDataset,
)
from invis_typing.vocab import text_to_ids


def make_session(key_times, duration=None, fps=30.0, key_ids=None, mode="keyboard", prompt="", path="mem"):
    key_times = np.asarray(key_times, dtype=np.float64)
    if duration is None:
        duration = (key_times.max() if len(key_times) else 0.0) + 1.0
    n = int(round(duration * fps)) + 1
    ts = np.arange(n) / fps
    if key_ids is None:
        key_ids = (np.arange(len(key_times)) % 26) + 1
    lm = np.zeros((n, 2, 21, 3), dtype=np.float32)
    lm[:, :, :, :2] = 0.5
    lm[:, :, 9, 1] = 0.45
    lm[:, :, :, 2] = np.arange(n, dtype=np.float32)[:, None, None] / n
    return {
        "path": path,
        "landmarks": lm,
        "present": np.ones((n, 2), dtype=bool),
        "timestamps": ts,
        "key_times": key_times,
        "key_ids": np.asarray(key_ids, dtype=np.int64),
        "prompt": prompt,
        "mode": mode,
        "fps": fps,
    }


def check_partition(session, samples, max_span=8.0):
    ids = list(session["key_ids"])
    got = [int(t) for s in samples for t in s["target"]]
    assert got == [int(i) for i in ids]
    times = session["key_times"]
    pos = 0
    prev_end = -np.inf
    for s in samples:
        n = len(s["target"])
        chunk_times = times[pos : pos + n]
        pos += n
        assert s["timestamps"][0] <= chunk_times[0]
        assert s["timestamps"][-1] >= chunk_times[-1] - 1.0 / session["fps"]
        assert chunk_times[-1] - chunk_times[0] <= max_span
        assert s["timestamps"][0] > prev_end
        prev_end = s["timestamps"][-1]
        assert len(s["timestamps"]) == len(s["landmarks"]) == len(s["present"])
        assert len(s["timestamps"]) >= ctc_min_frames(s["target"])
    assert pos == len(ids)


def test_empty_session():
    assert keyboard_samples(make_session([], duration=5.0)) == []


def test_single_key():
    s = make_session([2.0], duration=4.0)
    out = keyboard_samples(s)
    assert len(out) == 1
    assert out[0]["target"].tolist() == s["key_ids"].tolist()
    assert out[0]["timestamps"][0] == pytest.approx(1.4, abs=0.04)
    assert out[0]["timestamps"][-1] == pytest.approx(2.4, abs=0.04)


def test_single_key_at_very_start_and_end():
    s = make_session([0.0], duration=0.5)
    out = keyboard_samples(s)
    assert len(out) == 1
    assert out[0]["timestamps"][0] == 0.0
    s = make_session([0.49], duration=0.5)
    out = keyboard_samples(s)
    assert len(out) == 1
    assert out[0]["timestamps"][-1] == s["timestamps"][-1]


def test_continuous_typing_partition():
    rng = np.random.default_rng(0)
    times = 0.5 + np.cumsum(rng.uniform(0.1, 0.35, size=300))
    s = make_session(times)
    out = keyboard_samples(s)
    check_partition(s, out)
    assert len(out) > 5
    for chunk in out[:-1]:
        assert chunk["timestamps"][-1] - chunk["timestamps"][0] >= 3.0 - 0.1
    assert out[-1]["timestamps"][-1] - out[-1]["timestamps"][0] >= 2.5


def test_keys_more_than_max_apart():
    times = [1.0, 10.0, 20.0, 30.5]
    s = make_session(times)
    out = keyboard_samples(s)
    assert [len(c["target"]) for c in out] == [1, 1, 1, 1]
    check_partition(s, out)
    for c, t in zip(out, times):
        assert c["timestamps"][0] == pytest.approx(t - 0.6, abs=0.04)
        assert c["timestamps"][-1] == pytest.approx(t + 0.4, abs=0.04)


def test_split_prefers_largest_gap():
    times = list(np.arange(0.0, 4.0, 0.2)) + list(np.arange(5.5, 9.0, 0.2))
    s = make_session(np.array(times) + 1.0)
    out = keyboard_samples(s)
    check_partition(s, out)
    assert len(out[0]["target"]) == 20
    assert out[0]["timestamps"][-1] < 6.0
    assert out[1]["timestamps"][0] > 5.0


def test_no_overlap_between_chunks_on_split():
    times = 0.3 + np.arange(0, 20, 0.25)
    s = make_session(times)
    out = keyboard_samples(s)
    check_partition(s, out)
    for a, b in zip(out[:-1], out[1:]):
        assert a["timestamps"][-1] < b["timestamps"][0]


def test_last_key_near_end_of_recording():
    times = 0.5 + np.arange(0, 12, 0.3)
    s = make_session(times, duration=times[-1] + 0.05)
    out = keyboard_samples(s)
    check_partition(s, out)
    assert out[-1]["timestamps"][-1] == s["timestamps"][-1]


def test_last_key_after_last_frame_is_not_lost():
    times = 0.5 + np.arange(0, 6, 0.3)
    s = make_session(times, duration=times[-1] - 0.02)
    out = keyboard_samples(s)
    assert sum(len(c["target"]) for c in out) == len(times)


def test_final_chunk_not_tiny():
    times = 0.5 + np.concatenate([np.arange(0, 8.01, 0.2), [8.4, 8.6]])
    s = make_session(times)
    out = keyboard_samples(s)
    check_partition(s, out)
    assert len(out) == 2
    assert min(len(c["target"]) for c in out) >= 10


def test_targets_match_key_ids_with_custom_ids():
    times = 0.5 + np.arange(0, 15, 0.2)
    ids = np.array([text_to_ids("hello world ")[k % 12] for k in range(len(times))])
    s = make_session(times, key_ids=ids)
    out = keyboard_samples(s)
    check_partition(s, out)


def test_key_motion_frame_inside_chunk():
    rng = np.random.default_rng(1)
    times = 0.7 + np.cumsum(rng.uniform(0.08, 0.6, size=150))
    s = make_session(times)
    out = keyboard_samples(s)
    pos = 0
    for c in out:
        for t in times[pos : pos + len(c["target"])]:
            frame_t = s["timestamps"][int(np.argmin(np.abs(s["timestamps"] - t)))]
            assert c["timestamps"][0] <= frame_t <= c["timestamps"][-1]
        pos += len(c["target"])


def test_unsorted_key_times():
    times = np.array([3.0, 1.0, 2.0])
    s = make_session(times, key_ids=[3, 1, 2])
    out = keyboard_samples(s)
    assert [int(x) for c in out for x in c["target"]] == [1, 2, 3]


def test_fast_typing_all_keys_kept_and_ctc_feasible():
    times = 1.0 + np.arange(0, 12.0, 0.05)
    s = make_session(times, key_ids=[5, 6] * (len(times) // 2))
    out = keyboard_samples(s)
    check_partition(s, out)


def test_autorepeat_chunks_are_ctc_feasible():
    times = 1.0 + np.arange(0, 2.0, 0.033)
    s = make_session(times, key_ids=[38] * len(times))
    for c in keyboard_samples(s):
        assert len(c["timestamps"]) >= ctc_min_frames(c["target"])


def test_ctc_min_frames():
    assert ctc_min_frames([]) == 0
    assert ctc_min_frames([1, 2, 3]) == 3
    assert ctc_min_frames([1, 1, 2, 2, 2]) == 8


def test_table_samples():
    s = make_session([], duration=5.0, mode="table", prompt="  hello world ")
    out = table_samples(s)
    assert len(out) == 1
    assert out[0]["target"].tolist() == text_to_ids("hello world")
    assert len(out[0]["timestamps"]) == len(s["timestamps"])
    short = make_session([], duration=0.3, mode="table", prompt="aabbccddee")
    assert table_samples(short) == []
    assert table_samples(make_session([], duration=5.0, mode="table", prompt="   ")) == []


def test_build_samples_mixed():
    k = make_session(0.5 + np.arange(0, 10, 0.25))
    t = make_session([], duration=6.0, mode="table", prompt="abc")
    out = build_samples([k, t])
    assert sum(len(c["target"]) for c in out) == len(k["key_ids"]) + 3


def test_save_load_roundtrip(tmp_path):
    s = make_session(0.5 + np.arange(0, 4, 0.3))
    path = str(tmp_path / "s.npz")
    save_session(path, s["landmarks"], s["present"], s["timestamps"], s["key_times"], s["key_ids"], "", "keyboard")
    loaded = load_session(path)
    assert loaded["mode"] == "keyboard"
    assert loaded["fps"] == pytest.approx(30.0, rel=1e-3)
    np.testing.assert_array_equal(loaded["key_ids"], s["key_ids"])
    check_partition(loaded, keyboard_samples(loaded))


def test_augment_keeps_missing_hands_zero_and_shapes():
    rng = np.random.default_rng(0)
    s = make_session(0.5 + np.arange(0, 4, 0.3))
    s["present"][::7, 1] = False
    s["landmarks"][~s["present"]] = 0.0
    for _ in range(20):
        lm, pr, ts = augment(s["landmarks"], s["present"], s["timestamps"], rng)
        assert lm.shape[0] == pr.shape[0] == ts.shape[0]
        assert lm.dtype == np.float32
        assert np.all(lm[~pr] == 0.0)
        assert np.all(np.diff(ts) > 0)
        assert ts[0] == 0.0


def test_augment_rotates_about_centre():
    rng = np.random.default_rng(3)
    lm = np.zeros((5, 2, 21, 3), dtype=np.float32)
    lm[..., :2] = 0.5
    pr = np.ones((5, 2), dtype=bool)
    ts = np.arange(5) / 30.0
    out, _, _ = augment(lm, pr, ts, rng)
    assert np.all(np.abs(out[..., :2] - 0.5) < 0.06 + 0.01)


def test_augment_respects_min_frames():
    rng = np.random.default_rng(0)
    s = make_session([1.0], duration=1.0)
    n = len(s["timestamps"])
    for _ in range(50):
        lm, _, _ = augment(s["landmarks"], s["present"], s["timestamps"], rng, min_frames=n)
        assert len(lm) == n


def test_dataset_and_collate():
    k = make_session(0.5 + np.arange(0, 10, 0.25))
    samples = keyboard_samples(k)
    ds = TypingDataset(samples, augment_data=True)
    feats, lengths, targets, target_lengths = collate([ds[i] for i in range(len(ds))])
    assert feats.shape[0] == len(samples)
    assert int(lengths.max()) == feats.shape[1]
    assert int(target_lengths.sum()) == targets.shape[0] == len(k["key_ids"])

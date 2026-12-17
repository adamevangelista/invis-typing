import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from invis_typing.data import build_samples, feature_stats, load_sessions
from invis_typing.features import FEATURE_DIM, PER_HAND_DIM, FeatureStream, compute_features
from invis_typing.model import StreamingModel, TypingModel, load_model, save_model
from invis_typing.vocab import VOCAB_SIZE

DATA_DIR = os.path.join(ROOT, "data_synth")

torch.set_num_threads(1)


@pytest.fixture(scope="module")
def sessions():
    found = load_sessions(DATA_DIR)
    if not found:
        pytest.skip("no synthetic data")
    return found


@pytest.fixture(scope="module")
def pick(sessions):
    keyboard = [s for s in sessions if s["mode"] == "keyboard"]
    table = [s for s in sessions if s["mode"] != "keyboard"]
    chosen = keyboard[:1] + table[:1]
    gappy = max(sessions, key=lambda s: int((~s["present"]).sum()))
    if all(gappy is not c for c in chosen):
        chosen.append(gappy)
    return chosen


@pytest.fixture(scope="module")
def norm_stats(sessions):
    return feature_stats(build_samples(sessions[::10]))


def stream_features(landmarks, present, timestamps):
    fs = FeatureStream()
    return np.stack([fs.push(landmarks[i], present[i], timestamps[i]) for i in range(len(timestamps))])


def make_model(norm_stats, seed=0, **kwargs):
    torch.manual_seed(seed)
    model = TypingModel(FEATURE_DIM, VOCAB_SIZE, **kwargs)
    model.set_normalization(*norm_stats)
    return model.eval()


def run_stream(model, feats):
    sm = StreamingModel(model)
    return np.stack([sm.step(f) for f in feats])


def run_full(model, feats):
    with torch.no_grad():
        out, _ = model(torch.from_numpy(feats)[None])
    return out[0].numpy()


def test_feature_stream_matches_batch_on_real_sessions(pick):
    assert any((~s["present"]).any() for s in pick)
    for s in pick:
        batch = compute_features(s["landmarks"], s["present"], s["timestamps"])
        streamed = stream_features(s["landmarks"], s["present"], s["timestamps"])
        assert batch.shape == streamed.shape == (len(s["timestamps"]), FEATURE_DIM)
        assert np.isfinite(batch).all()
        np.testing.assert_array_equal(streamed, batch)


def test_feature_stream_missing_hands_and_first_frame(sessions):
    s = sessions[0]
    n = 80
    lm = s["landmarks"][:n].copy()
    pr = s["present"][:n].copy()
    ts = s["timestamps"][:n].copy()
    pr[0] = [False, True]
    pr[5:9, 0] = False
    pr[12, :] = False
    pr[13, 1] = False
    pr[20::7, 1] = False
    pr[40:45, :] = False
    lm[~pr] = 0.0
    lm[30, 1] = lm[29, 1]
    ts[50] = ts[49]
    ts[60] = ts[59] - 0.01
    ts[70:] += 1.0
    batch = compute_features(lm, pr, ts)
    streamed = stream_features(lm, pr, ts)
    np.testing.assert_array_equal(streamed, batch)
    assert np.isfinite(batch).all()
    per_hand = batch.reshape(n, 2, PER_HAND_DIM)
    np.testing.assert_array_equal(per_hand[..., -1], pr.astype(np.float32))
    assert not per_hand[~pr].any()
    assert not per_hand[0, :, 63:126].any()
    assert not per_hand[0, :, 128:130].any()
    assert not per_hand[0, :, 135:140].any()
    reappear = np.zeros_like(pr)
    reappear[1:] = pr[1:] & ~pr[:-1]
    assert not per_hand[reappear][:, 63:126].any()


def test_feature_stream_garbage_in_missing_hand_is_ignored(sessions):
    s = sessions[0]
    lm = s["landmarks"][:30].copy()
    pr = s["present"][:30].copy()
    ts = s["timestamps"][:30]
    pr[0, 0] = False
    pr[10:15, 1] = False
    clean = lm.copy()
    clean[~pr] = 0.0
    dirty = lm.copy()
    dirty[~pr] = np.nan
    expected = compute_features(clean, pr, ts)
    with np.errstate(invalid="ignore"):
        got_batch = compute_features(dirty, pr, ts)
        got_stream = stream_features(dirty, pr, ts)
    np.testing.assert_array_equal(got_batch, expected)
    np.testing.assert_array_equal(got_stream, expected)


def test_feature_stream_single_frame_and_reset(sessions):
    s = sessions[1]
    lm, pr, ts = s["landmarks"][:20], s["present"][:20], s["timestamps"][:20]
    fs = FeatureStream()
    first = [fs.push(lm[i], pr[i], ts[i]) for i in range(20)]
    fs.reset()
    second = [fs.push(lm[i].tolist(), pr[i].tolist(), ts[i]) for i in range(20)]
    np.testing.assert_array_equal(np.stack(first), np.stack(second))
    np.testing.assert_array_equal(first[0], compute_features(lm[:1], pr[:1], ts[:1])[0])
    assert compute_features(lm[:0], pr[:0], ts[:0]).shape == (0, FEATURE_DIM)


def test_streaming_model_matches_forward(pick, norm_stats):
    model = make_model(norm_stats)
    assert model.receptive_field == 29
    for s in pick[:2]:
        feats = compute_features(s["landmarks"][:200], s["present"][:200], s["timestamps"][:200])
        assert len(feats) > 3 * model.receptive_field
        np.testing.assert_allclose(run_stream(model, feats), run_full(model, feats), rtol=0, atol=1e-5)


def test_streaming_model_matches_forward_with_missing_hands(pick, norm_stats):
    model = make_model(norm_stats, seed=1, hidden=64, kernel=3, dilations=(1, 3, 9), gru_layers=1)
    assert model.receptive_field == 27
    s = pick[-1]
    feats = stream_features(s["landmarks"], s["present"], s["timestamps"])
    np.testing.assert_allclose(run_stream(model, feats), run_full(model, feats), rtol=0, atol=1e-5)


def test_streaming_model_short_sequence_and_reset(sessions, norm_stats):
    model = make_model(norm_stats, seed=2)
    s = sessions[2]
    feats = compute_features(s["landmarks"][:60], s["present"][:60], s["timestamps"][:60])
    sm = StreamingModel(model)
    short = np.stack([sm.step(f) for f in feats[:10]])
    np.testing.assert_allclose(short, run_full(model, feats[:10]), rtol=0, atol=1e-5)
    sm.reset()
    again = np.stack([sm.step(f) for f in feats])
    np.testing.assert_allclose(again, run_full(model, feats), rtol=0, atol=1e-5)


def test_streaming_model_is_eval_and_ignores_dropout(sessions, norm_stats):
    model = make_model(norm_stats, seed=3, dropout=0.5)
    model.train()
    s = sessions[3]
    feats = compute_features(s["landmarks"][:50], s["present"][:50], s["timestamps"][:50])
    streamed = run_stream(model, feats)
    assert not model.training
    np.testing.assert_allclose(streamed, run_full(model, feats), rtol=0, atol=1e-5)
    np.testing.assert_allclose(np.exp(streamed).sum(-1), 1.0, atol=1e-5)


def test_save_load_roundtrip(tmp_path, sessions, norm_stats):
    model = make_model(norm_stats, seed=4, hidden=32)
    path = tmp_path / "model.pt"
    save_model(model, path, val_cer=0.25, epoch=3)
    loaded, checkpoint = load_model(path)
    assert checkpoint["epoch"] == 3
    s = sessions[4]
    feats = compute_features(s["landmarks"][:40], s["present"][:40], s["timestamps"][:40])
    np.testing.assert_array_equal(run_full(loaded, feats), run_full(model, feats))

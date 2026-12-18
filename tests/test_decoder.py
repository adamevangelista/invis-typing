import itertools
import os
import sys
import time

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch.nn.functional as F

from invis_typing.decoder import (
    Lexicon,
    LiveTranscriber,
    WordDecoder,
    ctc_word_scores,
    greedy_decode,
    merge_non_chars,
    prefix_beam_search,
)
from invis_typing.vocab import BACKSPACE, BLANK, SPACE, TOKEN_TO_ID, VOCAB_SIZE, char_to_id, id_to_char

torch.set_num_threads(1)

SHAPE = [0.15, 0.45, 0.85, 0.85, 0.45, 0.15]


def random_log_probs(rng, T, chars):
    lp = np.full((T, VOCAB_SIZE), -30.0)
    ids = [BLANK, SPACE] + [TOKEN_TO_ID[c] for c in chars]
    for t in range(T):
        x = rng.normal(size=len(ids)) * 2
        lp[t, ids] = x - np.logaddexp.reduce(x)
    return lp


def brute_force(lp, chars):
    merged = merge_non_chars(lp)
    ids = [BLANK] + [TOKEN_TO_ID[c] for c in chars]
    out = {}
    for path in itertools.product(ids, repeat=lp.shape[0]):
        score = sum(merged[t, p] for t, p in enumerate(path))
        labels, prev = [], BLANK
        for p in path:
            if p != BLANK and p != prev:
                labels.append(p)
            prev = p
        key = "".join(id_to_char(c) for c in labels)
        out[key] = np.logaddexp(out.get(key, -np.inf), score)
    return out


def frame(rng, tok, p, noise=0.3):
    probs = np.exp(rng.normal(size=VOCAB_SIZE) * noise)
    probs[[tok, BLANK]] = 0
    probs = probs / probs.sum() * 0.03
    if tok == BLANK:
        probs[BLANK] = 0.97
    else:
        probs[tok] = p
        probs[BLANK] = 0.97 - p
    return np.log(probs)


def flat_frame(rng, tok, p, noise=0.3):
    probs = np.exp(rng.normal(size=VOCAB_SIZE) * noise)
    probs[tok] = 0
    probs = probs / probs.sum() * (1 - p)
    probs[tok] = p
    return np.log(probs)


def spell(text, peak=0.8, gap=3, idle=0, seed=0):
    rng = np.random.default_rng(seed)
    rows = [frame(rng, BLANK, 0.97) for _ in range(gap)]
    for ch in text:
        if ch == "_":
            rows += [frame(rng, BLANK, 0.97) for _ in range(idle)]
            continue
        tok = BACKSPACE if ch == "\b" else char_to_id(ch)
        rows += [frame(rng, tok, p * peak / 0.85) for p in SHAPE]
        rows += [frame(rng, BLANK, 0.97) for _ in range(gap)]
    return np.array(rows)


def spell_flat(text, peak=0.8, seed=0):
    rng = np.random.default_rng(seed)
    rows = [flat_frame(rng, BLANK, 0.95) for _ in range(2)]
    for ch in text:
        rows += [flat_frame(rng, char_to_id(ch), peak) for _ in range(2)]
        rows += [flat_frame(rng, BLANK, 0.95) for _ in range(2)]
    return np.array(rows)


@pytest.fixture(scope="module")
def decoder():
    lexicon = Lexicon()
    if not lexicon.words:
        pytest.skip("wordfreq not installed")
    return WordDecoder(lexicon)


def transcribe(decoder, text, **kw):
    tr = LiveTranscriber(decoder)
    for row in spell(text, **kw):
        tr.push(row)
    tr.flush()
    return tr


def test_greedy_decode_collapses_repeats():
    ids = [BLANK, 1, 1, BLANK, 1, 2, 2, BLANK]
    lp = np.full((len(ids), VOCAB_SIZE), -10.0)
    lp[np.arange(len(ids)), ids] = 0.0
    assert greedy_decode(lp) == [1, 1, 2]


def test_prefix_beam_search_matches_brute_force():
    rng = np.random.default_rng(0)
    for trial in range(20):
        chars = "ab" if trial % 2 else "abc"
        lp = random_log_probs(rng, int(rng.integers(1, 6)), chars)
        exact = brute_force(lp, chars)
        found = dict(prefix_beam_search(lp, beam=1000, prune=-1e9))
        for text, score in exact.items():
            if score > -50:
                assert found[text] == pytest.approx(score, abs=1e-6)


def test_prefix_beam_search_default_top_matches_exact():
    rng = np.random.default_rng(1)
    for _ in range(10):
        lp = random_log_probs(rng, 4, "abc")
        exact = brute_force(lp, "abc")
        best_text, best_score = prefix_beam_search(lp)[0]
        assert best_text == max(exact, key=exact.get)
        assert best_score == pytest.approx(exact[best_text], abs=0.01)


def test_ctc_word_scores_match_torch_ctc_loss():
    rng = np.random.default_rng(2)
    lp = random_log_probs(rng, 7, "abc")
    words = ["a", "ab", "abc", "aab", "cab", "bb"]
    scores = ctc_word_scores(lp, words)
    merged = torch.as_tensor(merge_non_chars(lp), dtype=torch.float64)
    for word, score in zip(words, scores):
        target = torch.tensor([[TOKEN_TO_ID[c] for c in word]])
        loss = F.ctc_loss(merged[:, None, :], target, torch.tensor([7]), torch.tensor([len(word)]), blank=BLANK)
        assert score == pytest.approx(-loss.item() * len(word), abs=1e-4)


def test_ctc_word_scores_match_brute_force():
    rng = np.random.default_rng(3)
    lp = random_log_probs(rng, 4, "ab")
    exact = brute_force(lp, "ab")
    words = [w for w in exact if w]
    for word, score in zip(words, ctc_word_scores(lp, words)):
        assert score == pytest.approx(exact[word], abs=1e-4)


def test_ctc_word_scores_impossible_words():
    rng = np.random.default_rng(4)
    lp = random_log_probs(rng, 3, "ab")
    scores = ctc_word_scores(lp, ["abab", "aaa", "ab", "aa"])
    assert scores[0] <= -1e8
    assert scores[1] <= -1e8
    assert np.isfinite(scores[2]) and scores[2] > -100
    assert np.isfinite(scores[3]) and scores[3] > -100
    assert len(ctc_word_scores(lp, [])) == 0


def test_lexicon_neighbours_count_transposition_as_one_edit(decoder):
    assert "the" in decoder.lexicon.neighbours("hte", 1, 25)
    assert "world" in decoder.lexicon.neighbours("wrold", 1, 25)
    assert all(w.startswith("won") for w in decoder.lexicon.neighbours("wonderfl", 2, 25, prefix="won"))


@pytest.mark.parametrize(
    "typed,expected,peak",
    [
        ("hte", "the", 0.8),
        ("hte", "the", 0.5),
        ("wrold", "world", 0.8),
        ("wrold", "world", 0.5),
        ("helo", "hello", 0.5),
        ("the", "the", 0.9),
        ("hello", "hello", 0.8),
        ("zyxwv", "zyxwv", 0.9),
    ],
)
def test_word_decoder_corrects_words(decoder, typed, expected, peak):
    word, alternatives = decoder.decode(spell_flat(typed, peak))
    assert word == expected
    assert alternatives[0] == word


def test_word_decoder_keeps_numbers(decoder):
    assert decoder.decode(spell_flat("4821"))[0] == "4821"
    assert decoder.decode(spell_flat("2026"))[0] == "2026"
    assert decoder.decode(spell("4821"))[0] == "4821"


def test_word_decoder_corrects_digit_misreads(decoder):
    assert decoder.decode(spell_flat("w0rld"))[0] == "world"
    assert decoder.decode(spell_flat("he1lo"))[0] == "hello"


def test_word_decoder_keeps_correct_words(decoder):
    for i, word in enumerate(["cat", "dog", "hat", "tho", "computer", "a", "i"]):
        assert decoder.decode(spell_flat(word, 0.8, seed=i))[0] == word


def test_word_decoder_empty_input(decoder):
    assert decoder.decode(np.zeros((0, VOCAB_SIZE))) == ("", [])


def test_word_decoder_prefix(decoder):
    word, _ = decoder.decode(spell_flat("nderful"), prefix="wo")
    assert word == "wonderful"


def test_word_decoder_speed(decoder):
    lp = spell_flat("wrold")
    decoder.decode(lp)
    start = time.perf_counter()
    for _ in range(5):
        decoder.decode(lp)
    assert (time.perf_counter() - start) / 5 < 0.1


def test_live_normal_words(decoder):
    assert transcribe(decoder, "hello world ").text() == "hello world "
    assert transcribe(decoder, "hello world").text() == "hello world "
    assert transcribe(decoder, "hello  world ").text() == "hello world "


def test_live_backspace_mid_word(decoder):
    assert transcribe(decoder, "helx\blo ").text() == "hello "
    assert transcribe(decoder, "hex\b\bello ").text() == "hello "


def test_live_backspace_into_committed_text(decoder):
    assert transcribe(decoder, "hi \b\bo ").text() == "ho "
    assert transcribe(decoder, "\b\bhello ").text() == "hello "
    assert transcribe(decoder, "wo \bnderful ").text() == "wonderful "
    assert transcribe(decoder, "comp \buter ").text() == "computer "


def test_live_pending_and_backspace_events(decoder):
    tr = LiveTranscriber(decoder)
    events = [e for e in (tr.push(row) for row in spell("ab\b")) if e]
    assert events == ["a", "b", "<bs>"]
    assert tr.pending() == "a"
    assert tr.text() == "a"


def test_live_repeated_letters_need_blank(decoder):
    tr = LiveTranscriber(decoder)
    rng = np.random.default_rng(0)
    l = TOKEN_TO_ID["l"]
    for tok in [BLANK, l, l, l, BLANK]:
        tr.push(frame(rng, tok, 0.9))
    assert tr.pending() == "l"
    for tok in [l, BLANK]:
        tr.push(frame(rng, tok, 0.9))
    assert tr.pending() == "ll"
    assert transcribe(decoder, "aaa ").text() == "aaa "


def test_live_long_idle(decoder):
    tr = transcribe(decoder, "__hello ", idle=500)
    assert tr.text() == "hello "
    tr = LiveTranscriber(decoder, idle_frames=20)
    for row in spell("hel_lo", idle=900):
        tr.push(row)
    assert len(tr.segment) < 120
    start = time.perf_counter()
    tr.flush()
    assert time.perf_counter() - start < 0.1
    assert tr.text() == "hello "
    tr = transcribe(decoder, "hi _", idle=500)
    assert tr.text() == "hi "
    assert len(tr.segment) <= 20


def test_live_reset(decoder):
    tr = transcribe(decoder, "hello ")
    tr.reset()
    assert tr.text() == "" and tr.segment == [] and tr.emissions == []

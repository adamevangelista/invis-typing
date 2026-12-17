import math
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from .vocab import BACKSPACE, BLANK, CHAR_IDS, NON_CHAR_IDS, OTHER, SPACE, id_to_char, text_to_ids

NEG_INF = -math.inf
CHAR_ID_SET = frozenset(CHAR_IDS)


def _lse(a, b):
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def greedy_decode(log_probs):
    best = np.argmax(log_probs, axis=-1)
    out = []
    prev = BLANK
    for tok in best:
        tok = int(tok)
        if tok != BLANK and tok != prev:
            out.append(tok)
        prev = tok
    return out


def merge_non_chars(log_probs):
    lp = np.array(log_probs, dtype=np.float64, copy=True)
    lp[:, BLANK] = np.logaddexp.reduce(lp[:, NON_CHAR_IDS], axis=1)
    lp[:, [SPACE, BACKSPACE, OTHER]] = -1e4
    return lp


def prefix_beam_search(log_probs, beam=12, prune=-9.0):
    lp = merge_non_chars(log_probs)
    beams = {(): (0.0, NEG_INF)}
    for t in range(lp.shape[0]):
        row = lp[t]
        candidates = [c for c in CHAR_IDS if row[c] > prune]
        nxt = defaultdict(lambda: [NEG_INF, NEG_INF])
        for prefix, (pb, pnb) in beams.items():
            total = _lse(pb, pnb)
            entry = nxt[prefix]
            entry[0] = _lse(entry[0], total + row[BLANK])
            last = prefix[-1] if prefix else None
            for c in candidates:
                p = row[c]
                extended = nxt[prefix + (c,)]
                if c == last:
                    entry[1] = _lse(entry[1], pnb + p)
                    extended[1] = _lse(extended[1], pb + p)
                else:
                    extended[1] = _lse(extended[1], total + p)
        ranked = sorted(nxt.items(), key=lambda kv: -_lse(*kv[1]))[:beam]
        beams = {k: tuple(v) for k, v in ranked}
    results = [("".join(id_to_char(c) for c in k), _lse(*v)) for k, v in beams.items()]
    return sorted(results, key=lambda r: -r[1])


def ctc_word_scores(log_probs, words):
    if not words:
        return np.zeros(0)
    lp = torch.as_tensor(merge_non_chars(log_probs), dtype=torch.float32)
    T = lp.shape[0]
    targets = [text_to_ids(w) for w in words]
    flat = torch.tensor([i for t in targets for i in t], dtype=torch.long)
    target_lengths = torch.tensor([len(t) for t in targets], dtype=torch.long)
    batch = lp[:, None, :].expand(T, len(words), lp.shape[1])
    input_lengths = torch.full((len(words),), T, dtype=torch.long)
    loss = F.ctc_loss(batch, flat, input_lengths, target_lengths, blank=BLANK, reduction="none", zero_infinity=False)
    scores = -loss.numpy().astype(np.float64)
    scores[~np.isfinite(scores)] = -1e9
    return scores


class Lexicon:
    def __init__(self, size=50000, language="en"):
        try:
            from wordfreq import top_n_list, word_frequency
        except ImportError:
            self.words = []
            self.log_freq = {}
            self.floor = math.log(1e-9)
            return
        words = [w for w in top_n_list(language, size) if w.isascii() and w.isalpha()]
        self.words = list(dict.fromkeys(w.lower() for w in words))
        self.log_freq = {w: math.log(max(word_frequency(w, language), 1e-9)) for w in self.words}
        self.floor = math.log(1e-9)

    def log_prob(self, word):
        return self.log_freq.get(word, self.floor)

    def neighbours(self, query, max_edits, limit, prefix=""):
        if not self.words or not query:
            return []
        from rapidfuzz import process
        from rapidfuzz.distance import OSA

        matches = process.extract(query, self.words, scorer=OSA.distance, score_cutoff=max_edits, limit=None)
        words = [m[0] for m in matches if m[0].startswith(prefix) and len(m[0]) > len(prefix)]
        return words[:limit]


class ContextLM:
    def __init__(self, name="distilgpt2"):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name).eval()

    @torch.no_grad()
    def score(self, context, words):
        context = context.strip()[-300:]
        ctx_ids = self.tokenizer(context, add_special_tokens=False).input_ids if context else []
        bos = self.tokenizer.bos_token_id
        ctx_ids = [bos if bos is not None else self.tokenizer.eos_token_id] + ctx_ids
        sequences, spans = [], []
        for w in words:
            word_ids = self.tokenizer(" " + w, add_special_tokens=False).input_ids
            sequences.append(ctx_ids + word_ids)
            spans.append((len(ctx_ids), len(ctx_ids) + len(word_ids)))
        width = max(len(s) for s in sequences)
        pad = self.tokenizer.eos_token_id
        ids = torch.tensor([s + [pad] * (width - len(s)) for s in sequences])
        mask = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in sequences])
        logp = torch.log_softmax(self.model(input_ids=ids, attention_mask=mask).logits, dim=-1)
        scores = []
        for row, (start, end) in enumerate(spans):
            positions = torch.arange(start, end)
            scores.append(logp[row, positions - 1, ids[row, positions]].sum().item())
        return np.array(scores)


class WordDecoder:
    def __init__(
        self, lexicon=None, lm_weight=0.5, oov_penalty=4.0, max_edits=2, neighbours=25, context_lm=None, typo_cost=5.0
    ):
        self.lexicon = lexicon if lexicon is not None else Lexicon()
        self.lm_weight = lm_weight
        self.oov_penalty = oov_penalty
        self.max_edits = max_edits
        self.neighbours = neighbours
        self.context_lm = context_lm
        self.typo_cost = typo_cost

    def typo_scores(self, words, raw):
        from rapidfuzz.distance import OSA

        scores = np.full(len(words), NEG_INF)
        for i, w in enumerate(words):
            for text, score in raw:
                if text != w:
                    dist = OSA.distance(w, text)
                    if dist <= self.max_edits:
                        scores[i] = max(scores[i], score - self.typo_cost * dist)
        return scores

    def decode(self, log_probs, context="", prefix=""):
        if len(log_probs) == 0:
            return "", []
        raw = [(prefix + text, score) for text, score in prefix_beam_search(log_probs)[:5] if text]
        if not raw:
            return "", []
        top = raw[0][0]
        if any(ch.isdigit() for ch in top):
            return top, [r[0] for r in raw[:3]]

        candidates = {}
        for text, _ in raw:
            if text.isalpha():
                candidates[text] = text in self.lexicon.log_freq
            for w in self.lexicon.neighbours(text, self.max_edits, self.neighbours, prefix):
                candidates[w] = True
        words = list(candidates)
        acoustic = ctc_word_scores(log_probs, [w[len(prefix):] for w in words])
        if self.typo_cost is not None and self.lexicon.words:
            acoustic = np.logaddexp(acoustic, self.typo_scores(words, raw))
        language = np.array([self.lexicon.log_prob(w) for w in words])
        oov = np.array([0.0 if candidates[w] else -self.oov_penalty for w in words])
        total = acoustic + self.lm_weight * language + oov

        if self.context_lm is not None and len(words) > 1:
            shortlist = np.argsort(-total)[:8]
            context_scores = self.context_lm.score(context, [words[i] for i in shortlist])
            total_short = acoustic[shortlist] + self.lm_weight * context_scores + oov[shortlist]
            order = shortlist[np.argsort(-total_short)]
        else:
            order = np.argsort(-total)
        ranked = [words[i] for i in order]
        return ranked[0], ranked[:3]


class LiveTranscriber:
    def __init__(self, word_decoder, idle_frames=20):
        self.decoder = word_decoder
        self.idle_frames = idle_frames
        self.reset()

    def reset(self):
        self.committed = ""
        self.segment = []
        self.emissions = []
        self.prev_token = BLANK
        self.alternatives = []
        self.quiet = 0

    def push(self, log_probs):
        token = int(np.argmax(log_probs))
        self.segment.append(np.asarray(log_probs))
        is_new = token != BLANK and token != self.prev_token
        self.prev_token = token
        self.quiet = 0 if is_new or token in CHAR_ID_SET else self.quiet + 1
        if not self.emissions and len(self.segment) > self.idle_frames and not is_new:
            self.segment = self.segment[-self.idle_frames:]
        elif self.emissions and self.quiet > self.idle_frames:
            del self.segment[-(self.idle_frames // 2) - 1]
        if not is_new:
            return None
        if token == SPACE:
            self.segment.pop()
            self.commit_word()
            return "<space>"
        if token == BACKSPACE:
            self.segment.pop()
            self.backspace()
            return "<bs>"
        if token == OTHER:
            return None
        self.emissions.append((token, len(self.segment) - 1))
        return id_to_char(token)

    def backspace(self):
        if self.emissions:
            _, frame = self.emissions.pop()
            self.segment = self.segment[:frame]
        elif self.committed:
            self.committed = self.committed[:-1]

    def commit_word(self):
        if self.emissions:
            partial = self.committed.split(" ")[-1]
            head = self.committed[: len(self.committed) - len(partial)]
            word, self.alternatives = self.decoder.decode(np.stack(self.segment), head, prefix=partial)
            if word:
                self.committed = head + word
        if self.committed and not self.committed.endswith(" "):
            self.committed += " "
        self.segment = []
        self.emissions = []

    def flush(self):
        self.commit_word()

    def pending(self):
        return "".join(id_to_char(t) for t, _ in self.emissions)

    def text(self):
        return self.committed + self.pending()

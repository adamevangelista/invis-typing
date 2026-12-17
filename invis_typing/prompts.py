import random

SENTENCES = [
    "the quick brown fox jumps over the lazy dog",
    "pack my box with five dozen liquor jugs",
    "how vexingly quick daft zebras jump",
    "sphinx of black quartz judge my vow",
    "we meet at 9 near the old bridge",
    "my phone number ends in 4821",
    "please send the report by friday",
    "there are 12 eggs left in the fridge",
    "she walked to the park after lunch",
    "the train leaves at 7 tomorrow morning",
    "open the window and let some air in",
    "i think we should try a different plan",
    "the meeting moved to room 305",
    "he bought 3 apples and 2 oranges",
    "keep your hands relaxed while typing",
    "the weather is cold but the sky is clear",
    "can you call me back in 10 minutes",
    "this project tracks fingers with a camera",
    "a small dog barked at the mail truck",
    "we drove 250 miles in one day",
    "the code works better after a good test",
    "jump over the fence and run home",
    "the river bends around the old hill",
    "type each word slowly then speed up",
    "music plays quietly in the next room",
    "the year 2026 is almost over",
    "write down your goals for next week",
    "zebra quilts and jazz make an odd mix",
]


def random_line(rng, words, n_words=(4, 9), digit_rate=0.12):
    out = []
    for _ in range(rng.randint(*n_words)):
        if rng.random() < digit_rate:
            out.append(str(rng.randint(0, 9999)))
        else:
            out.append(rng.choice(words))
    return " ".join(out)


def prompt_stream(path=None, seed=None, random_ratio=0.5):
    rng = random.Random(seed)
    if path:
        with open(path, encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
        while True:
            rng.shuffle(lines)
            yield from lines
    try:
        from wordfreq import top_n_list

        words = [w for w in top_n_list("en", 3000) if w.isascii() and w.isalpha()]
    except ImportError:
        words = sorted({w for s in SENTENCES for w in s.split() if w.isalpha()})
    pool = list(SENTENCES)
    while True:
        rng.shuffle(pool)
        for sentence in pool:
            yield sentence
            if rng.random() < random_ratio:
                yield random_line(rng, words)

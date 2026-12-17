LETTERS = "abcdefghijklmnopqrstuvwxyz"
DIGITS = "0123456789"

TOKENS = ["<blank>"] + list(LETTERS) + list(DIGITS) + ["<space>", "<bs>", "<other>"]
TOKEN_TO_ID = {t: i for i, t in enumerate(TOKENS)}
VOCAB_SIZE = len(TOKENS)

BLANK = TOKEN_TO_ID["<blank>"]
SPACE = TOKEN_TO_ID["<space>"]
BACKSPACE = TOKEN_TO_ID["<bs>"]
OTHER = TOKEN_TO_ID["<other>"]
CHAR_IDS = [TOKEN_TO_ID[c] for c in LETTERS + DIGITS]
NON_CHAR_IDS = [BLANK, SPACE, BACKSPACE, OTHER]


def char_to_id(ch):
    ch = ch.lower()
    if ch == " ":
        return SPACE
    if len(ch) == 1 and ch in TOKEN_TO_ID:
        return TOKEN_TO_ID[ch]
    return OTHER


def text_to_ids(text):
    return [char_to_id(c) for c in text]


def id_to_char(i):
    if i == SPACE:
        return " "
    token = TOKENS[i]
    return token if len(token) == 1 else ""


def ids_to_text(ids):
    return "".join(id_to_char(i) for i in ids)


def keycode_to_id(code):
    if code in (8, 127):
        return BACKSPACE
    if code == 32:
        return SPACE
    if 0 <= code < 128 and chr(code).isalnum():
        return char_to_id(chr(code))
    return OTHER

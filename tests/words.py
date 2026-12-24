"""A tokenizer of 128 made-up words, for the models with random weights."""

import re

LETTERS = "bcdfghklmn"


class Words:
    all_special_tokens = []
    all_special_ids = []
    chat_template = "none"

    def __len__(self):
        return 128

    def encode(self, text, add_special_tokens=False):
        found = re.findall(r"\w+|[^\w\s]", text)
        return [sum(map(ord, w)) % 100 if len(w) > 1 or w.isalnum() else 100 + ord(w) % 28 for w in found]

    def decode(self, ids):
        return "".join(f" {LETTERS[i // 10]}a{LETTERS[i % 10]}" if i < 100 else "." for i in map(int, ids))

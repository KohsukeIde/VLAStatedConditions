"""CPU-only, model-independent random suffix assignment for block 5."""
import hashlib
import json
from pathlib import Path
import random


def draw_words(draw, suite, task, episode):
    if draw not in (1, 2, 3) or suite != 'libero_object' or task not in range(10) or episode not in range(50):
        raise ValueError('random words require draw 1..3, libero_object, task 0..9, episode 0..49')
    words = Path(__file__).with_name('random_word_vocab.txt').read_text().splitlines()
    if len(words) != 200 or len(set(words)) != 200:
        raise ValueError('random word vocabulary must contain 200 unique words')
    key = json.dumps([draw, suite, task, episode], separators=(',', ':'))
    seed = int.from_bytes(hashlib.sha256(key.encode('utf-8')).digest(), 'big')
    return random.Random(seed).sample(words, 2)


def instruction(text, draw, suite, task, episode):
    words = draw_words(draw, suite, task, episode)
    return text.strip() + ' ' + ' '.join(words), words

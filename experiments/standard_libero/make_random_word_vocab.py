#!/usr/bin/env python3
"""Deterministic vocabulary: ordinary words unrelated to the task, minus repository instruction tokens.

Conservatively scan *all* text in source/data/document files, not only strings labelled
as instructions. Underscores and hyphens split task filenames into words. Exclude only
this candidate list, its generated output, run outputs, and the public README header
(author metadata and badges). Compressed
text data is scanned too. No external dictionary or benchmark installation is required.
"""
import gzip
from itertools import zip_longest
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
# Ordinary words with no bearing on a tabletop task: places, nature, culture and time (nouns),
# adjectives of weather, era and culture, and adverbs of time, frequency and stance. Words that
# could read as an instruction about the motion (manner adverbs such as "gently" or "quickly",
# speed, size, direction) are left out on purpose.
NOUNS = '''
weather morning evening midnight sunrise sunset river mountain forest ocean island valley desert
meadow cloud thunder lightning rainbow breeze horizon season winter summer autumn harvest history
music poetry theater festival holiday journey voyage harbor village city country language science
painting novel story planet galaxy comet riddle lesson chapter melody rhythm concert museum library
canyon glacier volcano prairie lagoon orchard vineyard castle temple cathedral parade carnival
marathon tournament election century decade weekend birthday anniversary vacation passport postcard
telescope violin piano guitar trumpet orchestra ballet opera sculpture portrait novelist poet painter
astronomer explorer pilgrim sailor shepherd monarch empire kingdom republic nebula meteor eclipse
tide coral reef dolphin whale eagle falcon sparrow tiger lion zebra giraffe elephant penguin kangaroo
butterfly philosophy geography biology chemistry mathematics democracy tradition legend myth
symphony folklore ritual monsoon savanna tundra fjord archipelago oasis summit plateau estuary
constellation aurora solstice equinox twilight dawn dusk
'''.split()
ADJECTIVES = '''
quiet distant ancient modern sudden vivid rare famous foreign rural urban tropical sunny rainy windy
cloudy misty foggy snowy humid arid early late annual weekly monthly historic medieval cosmic lunar
solar polar coastal alpine noble royal cultural musical poetic scientific political economic legal
medical civic vintage classical marine seasonal festive literary heroic mythical nautical botanical
celestial tropical wintry autumnal national global local equatorial arctic oceanic volcanic
rustic imperial baroque gothic
'''.split()
ADVERBS = '''
yesterday today tonight tomorrow usually perhaps indeed certainly honestly frankly finally recently
seldom often sometimes anyway meanwhile otherwise therefore however nonetheless apparently evidently
presumably probably possibly basically generally typically originally eventually lately formerly
hardly rarely annually nightly historically culturally politically scientifically traditionally
occasionally frequently ordinarily supposedly admittedly arguably notably seemingly
'''.split()
CANDIDATES = NOUNS + ADJECTIVES + ADVERBS

# Explicit forbidden semantic classes supplement the curated abstract-word source.
EXCLUDED = set('''left right top front back near on in under between above below behind beside
inside outside toward away upward downward pick put place open close turn push stack pull
lift move grasp grab hold slide rotate insert remove position arrange set one two three four
five six seven eight nine ten first second third red blue green yellow orange purple pink
white black gray grey brown silver golden bowl basket plate cup mug bottle drawer cabinet
stove table rack shelf book box pan pot spoon fork knife food object northern southern eastern
western slowly quickly carefully gently softly firmly smoothly rapidly steadily precisely exactly
fast slow quick careful gentle steady again then now stop wait up down tiny huge small large big
little'''.split())


# Folders written after the vocabulary was drawn are not instruction text: the released run outputs
# (episode records and the paper's generated assets) contain the drawn words.
RUN_OUTPUTS = {('reproduce', 'records'), ('reproduce', 'expected')}


def instruction_tokens(root=ROOT):
    """A superset of every instruction token in repository text, including task names."""
    tokens = set()
    excluded = {Path(__file__).resolve(), Path(__file__).with_name('random_word_vocab.txt').resolve()}
    for path in sorted(Path(root).rglob('*')):
        rel = path.relative_to(root)
        if (not path.is_file() or any(p.startswith('.') or p == '__pycache__' for p in rel.parts)
                or path.resolve() in excluded or rel.parts[:2] in RUN_OUTPUTS or rel.parts[:1] in RUN_OUTPUTS):
            continue
        if path.suffix not in {'.py', '.sh', '.txt', '.md', '.json', '.jsonl', '.csv', '.yaml', '.yml', '.bddl', '.gz'}:
            continue
        try:
            content = gzip.open(path, 'rt').read() if path.suffix == '.gz' else path.read_text()
        except UnicodeDecodeError:
            continue  # Binary assets cannot contain instruction strings in these text formats.
        if rel == Path('README.md'):
            content = re.sub(r'<div align="center">.*?</div>', '', content, flags=re.S)
        tokens.update(re.findall('[a-z]+', content.lower()))
    return tokens


def vocabulary():
    forbidden = instruction_tokens() | EXCLUDED
    # Interleave nouns, adjectives and adverbs so all three appear in the file.
    source = (w for triple in zip_longest(NOUNS, ADJECTIVES, ADVERBS) for w in triple if w)
    words = list(dict.fromkeys(w for w in source if w not in forbidden))
    if len(words) < 200:
        raise ValueError(f'only {len(words)} eligible words; curate more candidates')
    return words[:200]


if __name__ == '__main__':
    path = Path(__file__).with_name('random_word_vocab.txt')
    path.write_text('\n'.join(vocabulary()) + '\n')
    print(f'wrote 200 words to {path}')

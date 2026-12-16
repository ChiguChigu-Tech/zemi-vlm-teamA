"""T2T 用テキスト（TinyStories）。初回だけダウンロードして data/cache に保存する。"""
import os
import random

CACHE = os.path.join(os.path.dirname(__file__), "cache", "tinystories.txt")
SEP = "\n<|story|>\n"

_FALLBACK = [
    "Once upon a time, there was a little cat. The cat liked to play with a red ball.",
    "Tom and Lily went to the park. They saw a big tree and a small bird.",
    "One day, a girl found a blue box. She opened it and smiled.",
]


def load_stories(n: int) -> list[str]:
    if os.path.exists(CACHE):
        with open(CACHE, encoding="utf-8") as f:
            stories = f.read().split(SEP)
        if len(stories) >= n:
            return stories[:n]
    try:
        from datasets import load_dataset
        ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
        stories = [ex["text"].strip() for _, ex in zip(range(n), ds)]
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        with open(CACHE, "w", encoding="utf-8") as f:
            f.write(SEP.join(stories))
        return stories
    except Exception as e:  # ネットワークが無い環境での動作確認用
        print(f"[warn] TinyStories を読み込めませんでした（{e!r}）。内蔵の短文で代用します。")
        return _FALLBACK * max(1, n // len(_FALLBACK))


def split(stories, val_ratio=0.02, seed=0):
    rng = random.Random(seed)
    s = stories[:]
    rng.shuffle(s)
    k = max(1, int(len(s) * val_ratio))
    return s[k:], s[:k]


def random_window(story: str, max_len: int, rng: random.Random) -> str:
    if len(story) <= max_len:
        return story
    start = rng.randint(0, len(story) - max_len)
    return story[start : start + max_len]

"""自作トークナイザ：特殊トークン + 文字（ASCII） + 画像コード を1つの語彙にまとめる。

事前学習済みトークナイザ（nanoVLM が使う SmolLM2 の BPE）は使わない。
語彙の並び: [特殊トークン][文字][画像コード 0..K-1]
"""
SPECIALS = ["<pad>", "<bos>", "<eos>", "<boi>", "<eoi>", "<t2t>", "<i2t>", "<t2i>", "<i2i>", "<null>"]
CHARS = ["\n"] + [chr(i) for i in range(32, 127)]


class UnifiedTokenizer:
    def __init__(self, codebook_size: int):
        self.codebook_size = codebook_size
        self.itos = SPECIALS + CHARS
        self.stoi = {s: i for i, s in enumerate(self.itos)}
        self.img_offset = len(self.itos)
        self.vocab_size = self.img_offset + codebook_size
        for s in SPECIALS:  # self.bos, self.eoi などで参照できるようにする
            setattr(self, s.strip("<>"), self.stoi[s])

    def encode_text(self, text: str) -> list[int]:
        return [self.stoi[c] for c in text if c in self.stoi and c not in SPECIALS]

    def decode_text(self, ids) -> str:
        return "".join(self.itos[i] for i in ids if len(SPECIALS) <= i < self.img_offset)

    def encode_image(self, codes) -> list[int]:
        return [int(c) + self.img_offset for c in codes]

    def decode_image(self, ids) -> list[int]:
        return [int(i) - self.img_offset for i in ids]

    def is_image(self, i: int) -> bool:
        return i >= self.img_offset

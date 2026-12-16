"""4タスクを「1本のトークン列」に変換する。loss は出力部分だけにかける（それ以外は -100）。

T2T: <bos><t2t> text <eos>                               … text 全体に loss
I2T: <bos><i2t><boi> img <eoi> caption <eos>             … caption に loss
T2I: <bos><t2i> caption(or <null>) <boi> img <eoi>       … img に loss
I2I: <bos><i2i><boi> src <eoi> instruction <boi> tgt <eoi> … tgt に loss
"""
import torch

IGNORE = -100


def _join(parts):
    """parts = [(ids, 学習対象か)] -> (ids, labels)"""
    ids, labels = [], []
    for seg, train in parts:
        ids += seg
        labels += seg if train else [IGNORE] * len(seg)
    return ids, labels


def t2t(tok, text):
    return _join([([tok.bos, tok.t2t], False), (tok.encode_text(text) + [tok.eos], True)])


def i2t_prompt(tok, img_ids):
    return [tok.bos, tok.i2t, tok.boi] + img_ids + [tok.eoi]


def i2t(tok, img_ids, cap):
    return _join([(i2t_prompt(tok, img_ids), False), (tok.encode_text(cap) + [tok.eos], True)])


def t2i_prompt(tok, cap):
    body = [tok.null] if cap is None else tok.encode_text(cap)
    return [tok.bos, tok.t2i] + body + [tok.boi]


def t2i(tok, cap, img_ids):
    return _join([(t2i_prompt(tok, cap), False), (img_ids + [tok.eoi], True)])


def i2i_prompt(tok, src_ids, instr):
    return [tok.bos, tok.i2i, tok.boi] + src_ids + [tok.eoi] + tok.encode_text(instr) + [tok.boi]


def i2i(tok, src_ids, instr, tgt_ids):
    return _join([(i2i_prompt(tok, src_ids, instr), False), (tgt_ids + [tok.eoi], True)])


def collate(examples, pad_id):
    """右側パディング。因果マスクなので右パディングは左のトークンに影響しない。"""
    T = max(len(ids) for ids, _ in examples)
    ids = torch.full((len(examples), T), pad_id, dtype=torch.long)
    labels = torch.full((len(examples), T), IGNORE, dtype=torch.long)
    for b, (x, y) in enumerate(examples):
        ids[b, : len(x)] = torch.tensor(x)
        labels[b, : len(y)] = torch.tensor(y)
    return ids, labels

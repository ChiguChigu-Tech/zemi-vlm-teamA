"""Unified 型モデル：nanoVLM の LanguageModel（デコーダのみ Transformer）1本で
テキストトークンと画像トークンをまとめて次トークン予測する。

nanoVLM との違い
- ViT・Modality Projector を使わない（画像は VQ-VAE で離散トークン化して語彙に入れる）
- 重みはすべてランダム初期化（from_pretrained なし）
- 生成時に CFG（classifier-free guidance）と、出力トークン範囲の制限を行う
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.language_model import LanguageModel
from data.sequences import IGNORE


class UnifiedModel(nn.Module):
    def __init__(self, lm_cfg):
        super().__init__()
        self.cfg = lm_cfg
        self.lm = LanguageModel(lm_cfg)

    def forward(self, ids, labels=None):
        logits, _ = self.lm(ids)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)),
                                   labels[:, 1:].reshape(-1), ignore_index=IGNORE)
        return logits, loss

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def generate(self, prefix, max_new_tokens, temperature=1.0, top_k=0, allowed=None,
                 cfg_scale=1.0, uncond_prefix=None, stop_id=None):
        """prefix: (B, T)（バッチ内は同じ長さ）。allowed=(lo, hi) で出力できるトークンIDを [lo, hi) に制限。
        cfg_scale > 1 かつ uncond_prefix があれば CFG: logits = u + s * (c - u)。temperature=0 で貪欲法。"""
        self.eval()
        use_cfg = uncond_prefix is not None and cfg_scale != 1.0

        def prefill(p):
            out, cache = self.lm(p)
            return out[:, -1], cache, p.size(1)

        c_logits, c_cache, c_pos = prefill(prefix)
        if use_cfg:
            u_logits, u_cache, u_pos = prefill(uncond_prefix)

        out = []
        done = torch.zeros(prefix.size(0), dtype=torch.bool, device=prefix.device)
        for _ in range(max_new_tokens):
            logits = c_logits
            if use_cfg:
                logits = u_logits + cfg_scale * (c_logits - u_logits)
            if allowed is not None:
                mask = torch.full_like(logits, float("-inf"))
                mask[:, allowed[0]:allowed[1]] = 0
                logits = logits + mask
            if temperature <= 0:
                nxt = logits.argmax(-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k > 0:
                    kth = torch.topk(logits, top_k).values[:, -1:]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                nxt = torch.multinomial(F.softmax(logits, -1), 1)
            out.append(nxt)
            if stop_id is not None:
                done |= nxt.squeeze(1) == stop_id
                if done.all():
                    break
            o, c_cache = self.lm(nxt, kv_cache=c_cache, start_pos=c_pos)
            c_logits, c_pos = o[:, -1], c_pos + 1
            if use_cfg:
                o, u_cache = self.lm(nxt, kv_cache=u_cache, start_pos=u_pos)
                u_logits, u_pos = o[:, -1], u_pos + 1
        return torch.cat(out, 1)

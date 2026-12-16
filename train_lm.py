"""段階2：VQ-VAE を固定し、単一 Transformer を 4 タスク混合で学習する。

例) python train_lm.py --steps 6000
出力) checkpoints/lm.pt, checkpoints/lm_step0.pt（学習前：評価の before/after 比較用）, checkpoints/lm_log.json
"""
import argparse
import json
import math
import os
import random
import time

import torch

from common import build_lm, device, encode_images, load_vq, seed_all
from configs.config import TrainConfig
from data import sequences as S
from data.shapes import caption, random_edit, random_spec, render
from data.text import load_stories, random_window, split


class Batcher:
    """タスク混合のバッチを作る。画像はその場で描画し、固定した VQ-VAE でトークン化する。"""

    def __init__(self, tok, vq, stories, cfg, dev, seed):
        self.tok, self.vq, self.stories, self.cfg, self.dev = tok, vq, stories, cfg, dev
        self.rng = random.Random(seed)

    def example(self, task):
        """1サンプル分の材料を dict で返す（画像はまだトークン化しない）"""
        r = self.rng
        if task == "t2t":
            return {"kind": "t2t", "imgs": [], "text": random_window(r.choice(self.stories), self.cfg.max_text_len, r)}
        spec = random_spec(r)
        if task == "i2t":
            return {"kind": "i2t", "imgs": [render(spec)], "text": caption(spec)}
        if task == "t2i":
            cap = None if r.random() < self.cfg.cfg_drop_prob else caption(spec)
            return {"kind": "t2i", "imgs": [render(spec)], "text": cap}
        instr, tgt = random_edit(spec, r)
        return {"kind": "i2i", "imgs": [render(spec), render(tgt)], "text": instr}

    def batch(self, tasks):
        raw = [self.example(t) for t in tasks]
        all_imgs = [im for e in raw for im in e["imgs"]]
        codes = iter(encode_images(self.vq, all_imgs, self.dev) if all_imgs else [])
        tok, exs = self.tok, []
        for e in raw:
            img = [tok.encode_image(next(codes)) for _ in e["imgs"]]
            if e["kind"] == "t2t":
                exs.append(S.t2t(tok, e["text"]))
            elif e["kind"] == "i2t":
                exs.append(S.i2t(tok, img[0], e["text"]))
            elif e["kind"] == "t2i":
                exs.append(S.t2i(tok, e["text"], img[0]))
            else:
                exs.append(S.i2i(tok, img[0], e["text"], img[1]))
        ids, labels = S.collate(exs, tok.pad)
        return ids.to(self.dev), labels.to(self.dev)

    def sample_tasks(self, n):
        names, w = zip(*self.cfg.task_mix.items())
        return self.rng.choices(names, weights=w, k=n)


@torch.no_grad()
def evaluate(model, tok, val_batches):
    """テキスト部分・画像部分で分けた検証 loss（評価2で使う）"""
    model.eval()
    tot = {"text": [0.0, 0], "image": [0.0, 0]}
    for ids, labels in val_batches:
        logits, _ = model(ids)
        lg, y = logits[:, :-1], labels[:, 1:]
        valid = y != S.IGNORE
        nll = torch.nn.functional.cross_entropy(lg.reshape(-1, lg.size(-1)), y.clamp(min=0).reshape(-1),
                                                reduction="none").view_as(y)
        is_img = y >= tok.img_offset
        for k, m in (("text", valid & ~is_img), ("image", valid & is_img)):
            tot[k][0] += nll[m].sum().item()
            tot[k][1] += m.sum().item()
    model.train()
    return {f"val_{k}_loss": s / max(n, 1) for k, (s, n) in tot.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--n_tinystories", type=int, default=None)
    ap.add_argument("--vq", default="checkpoints/vq.pt")
    ap.add_argument("--out", default="checkpoints/lm.pt")
    args = ap.parse_args()

    cfg = TrainConfig()
    for k in ("steps", "batch_size", "n_tinystories"):
        if getattr(args, k): setattr(cfg, k, getattr(args, k))
    seed_all(cfg.seed)
    dev = device()

    vq, vq_cfg = load_vq(args.vq, dev)
    model, tok = build_lm(vq_cfg)
    model.to(dev).train()
    print(f"Unified Transformer params: {model.num_params() / 1e6:.2f}M  vocab={tok.vocab_size}  device={dev}")

    train_st, val_st = split(load_stories(cfg.n_tinystories), seed=cfg.seed)
    tr = Batcher(tok, vq, train_st, cfg, dev, seed=cfg.seed)
    va = Batcher(tok, vq, val_st, cfg, dev, seed=cfg.seed + 1)
    val_batches = [va.batch(va.sample_tasks(cfg.batch_size)) for _ in range(4)]

    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=cfg.lr, betas=(0.9, 0.95))
    lr_at = lambda s: cfg.lr * min(1.0, s / cfg.warmup_steps) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / cfg.steps)))
    use_amp = dev == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    step0 = os.path.join(os.path.dirname(args.out), "lm_step0.pt")
    torch.save({"model": model.state_dict(), "cfg": model.cfg}, step0)

    log = [{"step": 0, **evaluate(model, tok, val_batches)}]
    print(log[-1])
    t0 = time.time()
    for step in range(1, cfg.steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        ids, labels = tr.batch(tr.sample_tasks(cfg.batch_size))
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            _, loss = model(ids, labels)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if step % cfg.eval_every == 0 or step == cfg.steps:
            log.append({"step": step, "train_loss": loss.item(), **evaluate(model, tok, val_batches)})
            print({k: round(v, 4) if isinstance(v, float) else v for k, v in log[-1].items()}, f"{time.time()-t0:.0f}s")
            torch.save({"model": model.state_dict(), "cfg": model.cfg}, args.out)
            with open(os.path.splitext(args.out)[0] + "_log.json", "w") as f:
                json.dump(log, f, indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()

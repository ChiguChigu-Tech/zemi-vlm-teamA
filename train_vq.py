"""段階1：VQ-VAE を合成図形画像で学習する。

例) python train_vq.py --steps 3000
出力) checkpoints/vq.pt
"""
import argparse
import json
import os
import random
import time

import torch
import torch.nn.functional as F

from common import device, seed_all
from configs.config import VQConfig
from data.shapes import random_spec, render, to_tensor_batch
from models.vqvae import VQVAE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--out", default="checkpoints/vq.pt")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = VQConfig()
    if args.steps: cfg.steps = args.steps
    if args.batch_size: cfg.batch_size = args.batch_size
    seed_all(args.seed)
    dev = device()
    rng = random.Random(args.seed)

    model = VQVAE(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    print(f"VQ-VAE params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M  device={dev}")

    log, t0 = [], time.time()
    for step in range(1, cfg.steps + 1):
        x = to_tensor_batch([render(random_spec(rng)) for _ in range(cfg.batch_size)]).to(dev)
        recon, commit, idx = model(x)
        rec = F.mse_loss(recon, x)
        loss = rec + commit
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == cfg.steps:
            used = idx.unique().numel()
            log.append({"step": step, "recon": rec.item(), "commit": commit.item(), "codes_in_batch": used})
            print(f"step {step:5d} recon {rec.item():.4f} commit {commit.item():.4f} codes {used} ({time.time()-t0:.0f}s)")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save({"model": model.state_dict(), "cfg": cfg}, args.out)
    with open(os.path.splitext(args.out)[0] + "_log.json", "w") as f:
        json.dump(log, f, indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()

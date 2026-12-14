"""評価1：VQ-VAE の再構成品質（PSNR）とコードブック使用率。

python -m eval.eval_vq --vq checkpoints/vq.pt
"""
import argparse
import json
import math
import os
import random

import numpy as np
import torch

from common import device, load_vq, save_grid
from data.shapes import random_spec, render, to_tensor_batch, to_uint8


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * math.log10(255 ** 2 / mse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vq", default="checkpoints/vq.pt")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--out", default="outputs/eval_vq")
    args = ap.parse_args()
    dev = device()
    vq, cfg = load_vq(args.vq, dev)
    rng = random.Random(12345)  # 学習時と別の乱数系列
    imgs = [render(random_spec(rng)) for _ in range(args.n)]

    recons, codes = [], []
    for i in range(0, args.n, 200):
        c = vq.encode(to_tensor_batch(imgs[i:i + 200]).to(dev))
        codes.append(c.cpu())
        recons.extend(to_uint8(vq.decode(c)))
    codes = torch.cat(codes).flatten()

    counts = torch.bincount(codes, minlength=cfg.codebook_size).float()
    p = counts / counts.sum()
    perplexity = float(torch.exp(-(p[p > 0] * p[p > 0].log()).sum()))
    res = {
        "psnr_mean": float(np.mean([psnr(a, b) for a, b in zip(imgs, recons)])),
        "codebook_used": int((counts > 0).sum()),
        "codebook_size": cfg.codebook_size,
        "codebook_usage_ratio": float((counts > 0).float().mean()),
        "perplexity": perplexity,
    }
    os.makedirs(args.out, exist_ok=True)
    save_grid([x for pair in zip(imgs[:8], recons[:8]) for x in pair], f"{args.out}/recon.png", ncol=4)
    with open(f"{args.out}/result.json", "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))
    print(f"recon.png: 左=元画像 右=再構成（2枚1組）")


if __name__ == "__main__":
    main()

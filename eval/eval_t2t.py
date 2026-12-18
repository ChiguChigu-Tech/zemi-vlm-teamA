"""評価2：テキスト/画像に分けた検証 loss の推移と、文章の続き生成（マルチモーダル学習で文章力が壊れていないか）。

python -m eval.eval_t2t
"""
import argparse
import json
import os

import torch

from common import device, load_all
from data import sequences as S

PROMPTS = ["Once upon a time", "Tom and Lily went to the", "One day, a little dog"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vq", default="checkpoints/vq.pt")
    ap.add_argument("--lm", default="checkpoints/lm.pt")
    ap.add_argument("--log", default="checkpoints/lm_log.json")
    ap.add_argument("--out", default="outputs/eval_t2t")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    log = json.load(open(args.log))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        steps = [r["step"] for r in log]
        plt.figure(figsize=(6, 4))
        plt.plot(steps, [r["val_text_loss"] for r in log], label="val loss (text tokens)")
        plt.plot(steps, [r["val_image_loss"] for r in log], label="val loss (image tokens)")
        plt.xlabel("step"); plt.ylabel("cross entropy"); plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
        plt.savefig(f"{args.out}/loss_curve.png", dpi=120)
    except ImportError:
        print("[warn] matplotlib が無いのでグラフは省略")

    dev = device()
    vq, model, tok = load_all(args.vq, args.lm, dev)
    lines = []
    for p in PROMPTS:
        ids = torch.tensor([[tok.bos, tok.t2t] + tok.encode_text(p)], device=dev)
        out = model.generate(ids, 150, temperature=0.8, top_k=20, allowed=(0, tok.img_offset), stop_id=tok.eos)
        lines.append(f"**{p}**{tok.decode_text(out[0].tolist())}")
    text = "\n\n".join(lines)
    open(f"{args.out}/completions.md", "w").write(text)
    print(text)
    print("最終の検証loss:", {k: round(v, 4) for k, v in log[-1].items() if k.startswith("val")})


if __name__ == "__main__":
    main()

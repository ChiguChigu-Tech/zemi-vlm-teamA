"""評価4：T2I。CFG スケール × temperature の 4x4 グリッドを作り、各マスの属性正解率を自動採点する。

python -m eval.eval_t2i --caption "a red circle on the left"
"""
import argparse
import json
import os
import random

from common import device, gen_images, load_all, save_grid
from data import sequences as S
from data.shapes import detect, parse_caption, caption, random_spec

CFG_SCALES = [1.0, 2.0, 3.0, 5.0]
TEMPS = [0.5, 0.8, 1.0, 1.3]


def score(imgs, target):
    hits = [d == target for d in map(detect, imgs)]
    return sum(hits) / len(hits)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vq", default="checkpoints/vq.pt")
    ap.add_argument("--lm", default="checkpoints/lm.pt")
    ap.add_argument("--caption", default="a red circle on the left")
    ap.add_argument("--n_per_cell", type=int, default=8, help="各マスで採点に使う枚数")
    ap.add_argument("--n_captions", type=int, default=6, help="グリッド全体の正解率を出すキャプション数")
    ap.add_argument("--out", default="outputs/eval_t2i")
    args = ap.parse_args()
    dev = device()
    vq, model, tok = load_all(args.vq, args.lm, dev)
    uncond = S.t2i_prompt(tok, None)
    os.makedirs(args.out, exist_ok=True)

    rng = random.Random(4242)
    caps = [args.caption] + [caption(random_spec(rng)) for _ in range(args.n_captions - 1)]
    table, grid_imgs = {}, []
    for t in TEMPS:
        for s in CFG_SCALES:
            accs = []
            for ci, cap in enumerate(caps):
                imgs = gen_images(model, tok, vq, S.t2i_prompt(tok, cap), args.n_per_cell, dev,
                                  temperature=t, cfg_scale=s, uncond_ids=uncond)
                accs.append(score(imgs, parse_caption(cap)))
                if ci == 0:
                    grid_imgs.append(imgs[0])
            table[f"T={t},cfg={s}"] = sum(accs) / len(accs)
            print(f"temperature={t:<4} cfg={s:<4} 属性正解率={table[f'T={t},cfg={s}']:.2f}")

    save_grid(grid_imgs, f"{args.out}/grid.png", ncol=len(CFG_SCALES),
              labels_top=[f"cfg={s}" for s in CFG_SCALES], labels_left=[f"T={t}" for t in TEMPS])
    md = ["| temperature \\ cfg | " + " | ".join(map(str, CFG_SCALES)) + " |",
          "|---|" + "---|" * len(CFG_SCALES)]
    for t in TEMPS:
        md.append(f"| {t} | " + " | ".join(f"{table[f'T={t},cfg={s}']:.2f}" for s in CFG_SCALES) + " |")
    open(f"{args.out}/table.md", "w").write("\n".join(md) + "\n")
    with open(f"{args.out}/result.json", "w") as f:
        json.dump({"captions": caps, "accuracy": table}, f, indent=1)
    print("\n".join(md))
    print(f"grid.png のキャプション: {args.caption}")


if __name__ == "__main__":
    main()

"""評価5：I2I（指示による編集）。
- 変えるべき領域（元画像と正解画像で画素が違う所）が正解に近いか
- 変えてはいけない領域（同じ所）が保たれているか
- 編集後の属性が正しいか
をそれぞれ数値化する。

python -m eval.eval_i2i
"""
import argparse
import json
import os
import random

import numpy as np

from common import device, encode_images, gen_images, load_all, save_grid
from data import sequences as S
from data.shapes import detect, random_edit, random_spec, render


def region_err(pred, tgt, mask):
    if mask.sum() == 0:
        return None
    return float(np.abs(pred.astype(int) - tgt.astype(int))[mask].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vq", default="checkpoints/vq.pt")
    ap.add_argument("--lm", default="checkpoints/lm.pt")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--temperature", type=float, default=0.0, help="0 で貪欲法")
    ap.add_argument("--out", default="outputs/eval_i2i")
    args = ap.parse_args()
    dev = device()
    vq, model, tok = load_all(args.vq, args.lm, dev)
    rng = random.Random(999)

    edited, kept, attr_ok, by_kind, vis = [], [], 0, {}, []
    for i in range(args.n):
        src_spec = random_spec(rng)
        instr, tgt_spec = random_edit(src_spec, rng)
        src, tgt = render(src_spec), render(tgt_spec)
        code = encode_images(vq, [src], dev)[0]
        pred = gen_images(model, tok, vq, S.i2i_prompt(tok, tok.encode_image(code), instr), 1, dev,
                          temperature=args.temperature)[0]
        change = np.abs(src.astype(int) - tgt.astype(int)).sum(-1) > 0
        e, k = region_err(pred, tgt, change), region_err(pred, tgt, ~change)
        if e is not None: edited.append(e)
        kept.append(k)
        ok = detect(pred) == (tgt_spec.color, tgt_spec.shape, tgt_spec.pos)
        attr_ok += ok
        kind = instr.split()[0]
        by_kind.setdefault(kind, []).append(ok)
        if i < 6:
            vis += [src, tgt, pred]

    res = {
        "edited_region_mae": float(np.mean(edited)),   # 小さいほど良い（0-255）
        "kept_region_mae": float(np.mean(kept)),       # 小さいほど良い
        "attribute_accuracy": attr_ok / args.n,
        "accuracy_by_edit": {k: sum(v) / len(v) for k, v in by_kind.items()},
    }
    os.makedirs(args.out, exist_ok=True)
    save_grid(vis, f"{args.out}/examples.png", ncol=3, labels_top=["source", "target", "generated"])
    with open(f"{args.out}/result.json", "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

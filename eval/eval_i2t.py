"""評価3：I2T（キャプション生成）の属性正解率。学習前（lm_step0.pt）との比較を同時に出す。

python -m eval.eval_i2t
"""
import argparse
import json
import os
import random

from common import device, encode_images, gen_caption, load_all
from data.shapes import caption, parse_caption, random_spec, render


def run(vq_path, lm_path, specs, dev):
    vq, model, tok = load_all(vq_path, lm_path, dev)
    codes = encode_images(vq, [render(s) for s in specs], dev)
    hit = {"color": 0, "shape": 0, "pos": 0, "all": 0}
    samples = []
    for s, c in zip(specs, codes):
        text = gen_caption(model, tok, c, dev)
        pred = parse_caption(text)
        ok = [pred[0] == s.color, pred[1] == s.shape, pred[2] == s.pos]
        for k, v in zip(("color", "shape", "pos"), ok):
            hit[k] += v
        hit["all"] += all(ok)
        if len(samples) < 10:
            samples.append({"gt": caption(s), "pred": text})
    return {k: v / len(specs) for k, v in hit.items()}, samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vq", default="checkpoints/vq.pt")
    ap.add_argument("--lm", default="checkpoints/lm.pt")
    ap.add_argument("--before", default="checkpoints/lm_step0.pt")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", default="outputs/eval_i2t")
    args = ap.parse_args()
    dev = device()
    rng = random.Random(777)
    specs = [random_spec(rng) for _ in range(args.n)]

    res = {}
    for name, path in (("before", args.before), ("after", args.lm)):
        if os.path.exists(path):
            acc, samples = run(args.vq, path, specs, dev)
            res[name] = {"accuracy": acc, "samples": samples}
            print(name, {k: round(v, 3) for k, v in acc.items()})
    os.makedirs(args.out, exist_ok=True)
    with open(f"{args.out}/result.json", "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    for s in res.get("after", {}).get("samples", [])[:5]:
        print(f"  正解: {s['gt']:30s} 生成: {s['pred']}")


if __name__ == "__main__":
    main()

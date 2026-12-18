"""各スクリプトで共通に使う処理（モデルの読み込み・生成・画像保存）。"""
import os
import random

import numpy as np
import torch
from PIL import Image

from configs.config import VQConfig, LMConfig, TrainConfig
from data import sequences as S
from data.shapes import to_tensor_batch, to_uint8
from data.tokenizer import UnifiedTokenizer
from models.unified import UnifiedModel
from models.vqvae import VQVAE


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_vq(path, dev):
    ck = torch.load(path, map_location=dev, weights_only=False)
    vq = VQVAE(ck["cfg"]).to(dev)
    vq.load_state_dict(ck["model"])
    vq.tokens_per_image = ck["cfg"].tokens_per_image
    return vq.eval(), ck["cfg"]


def build_lm(vq_cfg, lm_cfg=None):
    tok = UnifiedTokenizer(vq_cfg.codebook_size)
    lm_cfg = lm_cfg or LMConfig()
    lm_cfg.lm_vocab_size = tok.vocab_size
    return UnifiedModel(lm_cfg), tok


def load_all(vq_path, lm_path, dev):
    vq, vq_cfg = load_vq(vq_path, dev)
    ck = torch.load(lm_path, map_location=dev, weights_only=False)
    model, tok = build_lm(vq_cfg, ck["cfg"])
    model.load_state_dict(ck["model"])
    return vq, model.to(dev).eval(), tok


def encode_images(vq, imgs, dev):
    """uint8 画像リスト -> 画像トークンIDのリスト（語彙のオフセット込みではない生コード）"""
    return vq.encode(to_tensor_batch(imgs).to(dev)).cpu().tolist()


# ---- 生成のショートカット ----
def gen_caption(model, tok, img_codes, dev, max_len=40):
    p = torch.tensor([S.i2t_prompt(tok, tok.encode_image(img_codes))], device=dev)
    out = model.generate(p, max_len, temperature=0, allowed=(0, tok.img_offset), stop_id=tok.eos)
    return tok.decode_text(out[0].tolist())


def gen_images(model, tok, vq, prompt_ids, n, dev, temperature=1.0, cfg_scale=1.0, uncond_ids=None, top_k=0):
    """prompt_ids（<boi> で終わる列）から n 枚の画像を生成して uint8 で返す。"""
    p = torch.tensor([prompt_ids] * n, device=dev)
    u = torch.tensor([uncond_ids] * n, device=dev) if uncond_ids is not None else None
    out = model.generate(p, vq.tokens_per_image, temperature=temperature, top_k=top_k, cfg_scale=cfg_scale, uncond_prefix=u,
                         allowed=(tok.img_offset, tok.vocab_size))
    codes = out - tok.img_offset
    return to_uint8(vq.decode(codes))


def save_grid(imgs, path, ncol, labels_top=None, labels_left=None, scale=2):
    """uint8 画像を並べて保存（ラベルは任意）"""
    from PIL import ImageDraw
    h, w = imgs[0].shape[:2]
    h, w = h * scale, w * scale
    pad_l = 70 if labels_left else 0
    pad_t = 16 if labels_top else 0
    nrow = (len(imgs) + ncol - 1) // ncol
    canvas = Image.new("RGB", (pad_l + ncol * (w + 2), pad_t + nrow * (h + 2)), (200, 200, 200))
    d = ImageDraw.Draw(canvas)
    for i, im in enumerate(imgs):
        r, c = divmod(i, ncol)
        canvas.paste(Image.fromarray(im).resize((w, h), Image.NEAREST), (pad_l + c * (w + 2), pad_t + r * (h + 2)))
    for c, t in enumerate(labels_top or []):
        d.text((pad_l + c * (w + 2) + 2, 2), t, fill=(0, 0, 0))
    for r, t in enumerate(labels_left or []):
        d.text((2, pad_t + r * (h + 2) + h // 2 - 5), t, fill=(0, 0, 0))
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    canvas.save(path)

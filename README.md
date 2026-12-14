# zemi-vlm-teamA：Unified 型 小型 VLM（ゼロから学習）

テキストと画像を同じ「トークン列」として扱い、**1本の Transformer** で次トークン予測するモデルです。
事前学習済みの重み・トークナイザは一切使いません。

| 機能 | 入力 → 出力 |
|---|---|
| T2T | 文章の書き出し → 続き |
| I2T | 画像 → キャプション（例: `a red circle on the left`） |
| T2I | キャプション → 画像（CFG 対応） |
| I2I | 画像 + 編集指示（例: `make it blue`） → 編集後の画像 |

## 仕組み

```
画像 64x64 ──VQ-VAE──> 8x8 = 64 個のコード（0〜511）
                                │  語彙に「画像トークン」として追加
テキスト ──文字単位トークナイザ──┤
                                ▼
       [特殊トークン | 文字 | 画像コード] の1つの語彙
                                ▼
         デコーダのみ Transformer（nanoVLM の LanguageModel を流用）
```

- データ：合成図形（色4×形3×位置2）＋ TinyStories。正解が分かるので評価を自動採点できる。
- nanoVLM からの変更点：ViT（SigLIP）・Modality Projector・SmolLM2 の重みとトークナイザを削除し、
  VQ-VAE と自作トークナイザで置き換えた。Transformer 本体（RoPE・GQA・KV キャッシュ）は流用（Apache-2.0、`docs/nanoVLM_LICENSE`）。

## ファイル構成

```
configs/config.py     設定（ここだけ変えればよい）
data/shapes.py        合成図形の生成・キャプション・編集指示・自動採点用の検出器
data/text.py          TinyStories の読み込み
data/tokenizer.py     特殊トークン + 文字 + 画像コードの語彙
data/sequences.py     4タスクをトークン列に変換（loss をかける範囲もここで決める）
models/vqvae.py       VQ-VAE（EMA コードブック・dead code リセット）
models/language_model.py  nanoVLM から流用した Transformer
models/unified.py     Unified モデル（学習・CFG 付き生成）
train_vq.py           段階1：VQ-VAE の学習
train_lm.py           段階2：Transformer の学習（4タスク混合）
eval/eval_vq.py       評価1：再構成 PSNR・コードブック使用率
eval/eval_t2t.py      評価2：テキスト/画像別の検証 loss 曲線・文章生成
eval/eval_i2t.py      評価3：キャプションの属性正解率（学習前との比較つき）
eval/eval_t2i.py      評価4：CFG × temperature の 4x4 グリッド
eval/eval_i2i.py      評価5：編集領域／保持領域の誤差・属性正解率
report.md             提出レポート
```

## 実行方法（Google Colab、GPU: T4）

```bash
pip install -r requirements.txt
python train_vq.py            # 段階1（目安 10〜20 分）
python -m eval.eval_vq
python train_lm.py            # 段階2（目安 30〜60 分）
python -m eval.eval_t2t
python -m eval.eval_i2t
python -m eval.eval_t2i
python -m eval.eval_i2i
```

結果は `outputs/` に、チェックポイントは `checkpoints/` に保存されます（どちらも Git には含めない）。
動作確認だけなら `--steps 50` のように短くして実行できます。

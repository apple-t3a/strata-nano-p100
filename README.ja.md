# Tesla P100 で Nano を回す — Mistral 5 Nano（NemoChonk-Nano-95B-A7B）を sm_60 で 72.7 tok/s

Mistral の 95B MoE **NemoChonk-Nano-95B-A7B** を、公式 Strata がこのモデルについて
「非対応」と名指ししている **Tesla P100 16 GB（Pascal、sm_60）1枚**で
**72.7 tokens/s**（decode、参照実装との照合付き）まで持っていった記録です。

このリポジトリには、実測結果・再現用の設定記録・Pascal 最適化プレイブックを
まとめています。エンジンの変更分は [engine/](engine/) にあります。[Strata](https://github.com/Niko1221/Strata)
（MIT、Niko Veit 氏）へのパッチと、Nano／sm_60 用の新規ソース一式です。
モデルの重みは配布していません。

## 実測値（P100 1枚、PCIe Gen3 x16）

| 生成長 | decode 速度 |
|---|---|
| 64 トークン（warm） | **72.66 tok/s** |
| 256 トークン（warm） | 66.37 tok/s |
| 512 トークン（warm） | 65.79 tok/s |
| 64 トークン（cold） | 42.96 tok/s |

- 重みは MXFP4（専門家が出荷される形式そのまま）、SSD から供給。
- 正しさ：llama.cpp 参照に対して prefill／decode 両経路で top-1 一致 32/32、
  KL 平均 ≈ 1.7e-03。採用した最適化は、特記なき限りビット同一です。
- フェーズごとの全記録：[RESULTS-phase15.md](RESULTS-phase15.md)
- prefill（フェーズ17）：512 トークンで 129 tok/s、**8,192 で 413 tok/s**、
  **16,368 で 446 tok/s**。詳細は [RESULTS-phase17.md](RESULTS-phase17.md)。
  下のエンジンパッチはまだフェーズ15時点の姿なので、prefill の数字は
  まだ再現できません。
- 再現用の設定記録：[REPRODUCING.md](REPRODUCING.md)
- 失敗・不採用の記録：[FAILURES.md](FAILURES.md)

## 環境

| | |
|---|---|
| GPU | Tesla P100 16 GB、PCIe Gen3 x16（x1 ライザーの2枚目はこのモデルでは不使用） |
| CPU | AMD Ryzen 7 3700X |
| RAM | 48 GB DDR4-2666（DOCP） |
| エンジン | Strata 作業コピー、自前 sm_60 ビルド（MSVC＋CUDA 12.8）、Nano trunk 手書き |
| 階層 | VRAM 専門家常駐 10.5 GiB＋RAM 32 GiB、SLRU 追い出し、ミス専門家は CPU（AVX2）で計算 |
| OS | Windows 11 |

## 2.4 → 72.7 tok/s の内訳

出発点は「正しいけど遅い」全常駐ビルドの 2.4 tok/s でした。効いた順に、
毎トークンの空回し同期の撤去、定数テーブル参照の warp shuffle 化、
ピン留め RAM 階層、実生成分布プロファイルに基づく SLRU 追い出し、
ミス専門家を転送せず CPU で計算する方式、二乗 ReLU 後の約 89% の厳密ゼロの活用、
そして sm_60 向け MXFP4 カーネルの書き直し（PRMT＋packed half2）です。
GPU 2枚分割も実測して不採用にしました（19〜21 tok/s、カード間部分和同期が支配的）。
詳細は結果ログと失敗記録にあります。

再利用できる教訓は [P100-PLAYBOOK.md](P100-PLAYBOOK.md) に集約しています。
設計前のリンク幅実測、sm_60 のカーネル作法、階層オフロード設計、CPU ミス実行、
活性化スパース性、そして測定・照合の規律です。

## エンジン本体

コードは [engine/](engine/) にあります。本家 Strata（ベースコミット `781d7d5`）へのパッチと、Nano／sm_60 用の新規ソースファイルです。適用手順は [engine/README.md](engine/README.md) を見てください。

## 留保

- 公開中のエンジンパッチはフェーズ15（decode）時点の姿です。フェーズ17の
  prefill 実測は [RESULTS-phase17.md](RESULTS-phase17.md) に記録し、パッチの
  更新は準備中です。
- 文脈上限はこのビルドで 16,384 トークン。KV 2K 超の疎 Attention 経路は
  実装済みですが数値未検証です。
- 投機的デコード（公式 DMTP-5 drafter）は検討中で、未実装です。

## クレジット

- エンジン基盤：Strata（Niko Veit 氏、MIT）
- モデル：Mistral AI、NemoChonk-Nano-95B-A7B-Preview（modified MIT open-weight）

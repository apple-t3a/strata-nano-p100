# フェーズ15 最終報告：Nano 1枚最適化 第2ラウンド（50突破・70到達、その先）

- **実施日**: 2026-12-21
- **対象作業コピー**: `C:\AI\strata-qwen4\src\Strata`（インストール済み Strata 本体・本線 8325・`strata update` には一切非接触）
- **実測ハードウェア**:
  - GPU: Tesla P100-PCIE-16GB（PCIe Gen3 x16、Bus `08:00.0`、`CUDA_VISIBLE_DEVICES=1`、`nvidia-smi` GPU 2、TCC モード、HBM2 実効上限 **574 GB/s**）
  - CPU / RAM: AMD Ryzen 7 3700X（8コア / 16スレッド、Zen 2、32 MB L3）＋ **48 GB DDR4-2133**（デュアルチャネル理論帯域 **34.13 GB/s**）
- **対象モデル**:
  - ベンチ / 自己照合（SSD）: `NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE`（`gguf-ssd`）
  - 公式照合（D: HDD）: `NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE` vs `ref_mxfp4.lgr`（llama.cpp 参照）

---

## 1. 要旨（エグゼクティブサマリ）

Tesla P100 1枚のまま通常 decode の抜本最適化を 6 段階（変更1〜変更6C）にわたり実施した結果、目標の **50 tok/s を変更1の時点で突破（50.64 tok/s）** し、最終的に **GEN 64 warm2 で 70.72 tok/s（14.14 ms/tok、+53.9%）**・**GEN 256 warm2 で 65.60 tok/s（+47.2%）**・**GEN 512 warm2 で 62.33 tok/s（+42.6%）** に到達しました。

| 指標（`plain`、10.5 GiB VRAM + 32 GiB RAM、SLRU、既定値） | フェーズ13 再現ベースライン | フェーズ15 最終確定値 | 改善幅 | 50 tok/s 比 |
|---|---:|---:|---:|---:|
| **GEN 64×2 warm2** | **45.95 tok/s** (21.76 ms/tok) | **70.72 tok/s** (`14.14 ms/tok`) | **+24.77 tok/s (+53.9%, -7.62 ms)** | **+20.72 tok/s (+41.4%)** |
| **GEN 64×2 cold** | 33.59 tok/s (29.77 ms/tok) | **42.96 tok/s** (`23.28 ms/tok`) | **+9.37 tok/s (+27.9%, -6.49 ms)** | — |
| **GEN 256×2 warm2** | **44.56 tok/s** (22.44 ms/tok) | **65.60 tok/s** (`15.24 ms/tok`) | **+21.04 tok/s (+47.2%, -7.20 ms)** | **+15.60 tok/s (+31.2%)** |
| **GEN 256×2 cold** | 36.42 tok/s (27.46 ms/tok) | **45.93 tok/s** (`21.77 ms/tok`) | **+9.51 tok/s (+26.1%, -5.69 ms)** | — |
| **GEN 512×2 warm2** | *(P13 確定 43.72 tok/s)* | **62.33 tok/s** (`16.04 ms/tok`) | **+18.61 tok/s (+42.6%)** | **+12.33 tok/s (+24.7%)** |
| **GEN 512×2 cold** | — | **47.48 tok/s** (`21.06 ms/tok`) | — | — |
| **公式 llama.cpp 照合 (`win`)** | top-1 32/32, KL `1.72e-03`, top-10 `9.88` | **top-1 32/32, KL `1.33e-03`, top-10 `9.81`** | **KL 改善** | 全経路合格 |

※ 参考：回収した VRAM を使った安全上限 **10.8 GiB**（3,469 slots, 空き 144 MiB）でも全テスト完走し、VRAM ヒット率が全域で向上（GEN 64 warm2: `70.25 tok/s` / hit 86.82%、GEN 256 warm2: `64.02 tok/s` / hit 82.37%、cold hit 率 +0.6〜+0.8pt）。

---

## 2. 開始前作業：フェーズ13 ベースラインの復元と再現確認

フェーズ14（2枚化）の未完変更 3 ファイル（`model.cpp`, `nano_trunk.cuh`, `nano_trunk.cu`）を `C:\AI\strata-nano-work\phase15\p14_backup\` へ退避し、2枚専用実験コード（`ar_fp16`, `k_nano_allreduce_f16`/`_prof`, `k_sum_lat_hits_only`, `NCARD==2` CPUミス分岐、`qkv_rows >= 4096` 等）を完全に撤去してフェーズ13最終採用状態へ復元しました（無害かつ有益な `model.cpp` の PCI バス ID 起動ログ出力のみ維持）。

復元ビルド（`build\nano-p10-1c`）での同一条件再実測（`base_out.txt`）：
- **GEN 64×2 plain**: cold **33.59 tok/s**, **warm2 45.95 tok/s**（21.76 ms/tok） → フェーズ13確定値 `45.71〜46.34 tok/s` を厳密再現。
- **GEN 256×2 plain**: cold **36.42 tok/s**, **warm2 44.56 tok/s**（22.44 ms/tok） → フェーズ13確定値 `44.57〜44.92 tok/s` を厳密再現。
- **GEN 64×2 `prof1` (warm2)**: `attn=9.20, sum_a=0.38, route=1.55, cpu=9.85, exp=10.74, moe_rest=3.70, head=1.49` → フェーズ13内訳と完全一致。

---

## 3. 各変更の設計・単独寄与・採用判定

最適化に先立ち、ストリーム同期を入れない非破壊イベント計測器 **`FNX_NANO_PROF=2`** を実装してオーバーラップを壊さずに全 30 サブカーネルの実時間・CPU 露出時間・ReLU² 活性スパース率を X 線可視化しました。これにより以下の 3 つの重大なボトルネックを発見しました：
1. `attn 9.20 ms` は帯域下限ではなく、`k_delta` に **512 B スタックスピル（ローカルメモリ退避）** が発生しており 2.07 ms（実効 24 GB/s）を消費していた。
2. `k_exp_down_mxfp4_hits` が **34,368 B の共有メモリ** を消費して占有率 12.5%（1 ブロック/SM）に落ち込み、かつ `mxfp4_block_dot_shfl` が 17 B あたり 80 回の MIO 命令を叩いて 150 GB/s で詰まっていた。
3. MoE 活性 `acts`（ReLU²）は **要素の 89.28%・8要素クォータの 45.55%・16要素半ブロックの 24.82%・32要素ブロックの 9.87% が完全ゼロ** だった。

### 変更ステップ別トレードオフと累積寄与（GEN 64×2 `plain` warm2、10.5 GiB）

| ステップ | 主な実装内容（変更ファイル） | GEN 64 warm2 (plain) | 単独増分 | GEN 64 cold (plain) | `prof2` GPU 合計 `sum_cats` | 照合結果 | 採否 |
|---|---|---:|---:|---:|---:|---|---|
| **ベースライン** | フェーズ13復元（SLRU, `cpu_miss=1`, `steal=2`, 7T） | **45.95 tok/s** (21.76 ms) | — | 33.59 | 22.09 ms | P13 基準 | 基準 |
| **変更1** | `k_delta` 完全レジスタ化（スタック 512→0 B）・`gdp_state` パック（+36 MiB VRAM）・`NCARD==1` `sum_a` 40回 D2D コピー撤去（`nano_trunk.cu`） | **50.64 tok/s** (19.75 ms) | **+4.69** (-2.01 ms) | 35.51 | 20.07 ms (-2.02) | 自己 `win` 32/32, KL `2.70e-04` | **採用（50突破）** |
| **変更2** | MXFP4 v1 刷新：`PRMT` (`__byte_perm`) + `__hfma2`（MIO 80→9命令/blk）、`exp_down` smem 34→14.7 KB（占有率 4×）、`exp_up` 32/32レーン稼働（`nano_trunk.cu`） | **53.37 tok/s** (18.74 ms) | **+2.73** (-1.01 ms) | 36.22 *(s0)* | ~18.99 ms (-1.08) | **公式 `win` 32/32, KL `1.69e-03`** | **採用** |
| **変更3** | HC / GDP / MoE / Route 大型融合（-377起動/tok, -56 D2H/tok）：`k_hc_moe_attn_read_q8`, `k_hc_write_read_q8`, `k_gdp_pre_fused`, `k_gdp_gate_q8`, `k_relu_clamp_sqr_q8`, `k_rmsnorm_lat_q8`（`nano_trunk.cuh/.cu`） | **57.01 tok/s** (17.54 ms) | **+3.64** (-1.20 ms) | 36.93 | 17.33 ms (-1.66) | 自己 `win` 32/32, KL `4.90e-04` | **採用** |
| **変更4A** | FP16 Router (`L.gate_inp_f16`, +84 MiB VRAM, 帯域半減)・2段1同期 `k_nano_route_t1`・GDP 6投影/DSA 5投影単一起動 `k_q8s_segs6_t1`・ゼロスキップ `k_q8s_single_t1`・16レーン `latent_up`・24blk HC write（`model.hpp/.cpp`, `nano_trunk.cu`） | **59.23 tok/s** (16.88 ms) | **+2.22** (-0.66 ms) | 37.52 *(s0: 38.26)* | 16.08 ms (-1.25) | 自己 `win` 32/32, KL `8.97e-04` | **採用** |
| **変更4B** | **MXFP4 v2**：IEEE-754 E2M1→FP16 恒等式 `((u<<12)&0x80008000)\|((u<<9)&0x0E000E00)` × `16384.0h`（PRMT全廃、160→60 INT ops/blk）＋ `wbuf` 撤去直接 `__ldg`＋単一セグメント Q8S（`gdp_qkv` **550 GB/s**）＋ zero-copy mapped `pin_cpu_tmp_lat`＋冗長同期削除（`nano_trunk.cu`） | **63.90 tok/s** (15.65 ms) | **+4.67** (-1.23 ms) | 39.30 *(s0: 40.59)* | 14.50 ms (-1.58) | 自己 `win` 32/32, KL `1.02e-03` | **採用** |
| **変更5** | 未使用 Flash-Next バッファ＋KVプール（~115 MiB）を `#if !FNX_NANO` 除外（`engine.cu`）、`nt.rows` 64→16 縮小（~45 MiB、`nano_trunk.cu`）→ **計 +230 MiB 純回収**（10.5 GiB 時空き 450 MiB）。OOM 境界を実測特定（10.8 GiB 安全、10.9〜11.0 GiB で OOM） | 63.68 *(10.5)* / 61.54 *(10.8, file_miss揺らぎ)* | VRAM +230 MiB | 39.23 | 14.77 *(R=4 A/B後、次段で最速側のみ採用)* | 自己 `win` 32/32, KL `1.02e-03` | **VRAM回収採用・Q8S回帰部のみ戻し** |
| **変更6A** | **CPU AVX2 刷新**（`nano_cpu_moe.hpp`）：4行アンロール `up`（行間またぎ `_MM_HINT_NTA`）＋ ReLU² 疎クォータ15通りコンパイル時特殊化 4行アンロール `down`（ビット厳密 FP32 で **0.131 ms/exp = 実効 25.4 GB/s**）＋ Q8S 実測最速構成統合（`nano_trunk.cu`） | **66.35 tok/s** *(7T)* / **66.60** *(8T)* (15.02 ms) | **+2.45〜+2.70** (-0.63 ms) | **41.97** *(7T)* | 14.31 ms (-0.19) | 自己 `win` 32/32, KL `1.02e-03` | **採用** |
| **変更6B** | **5大メガ融合＋MXFP4 v3**：`k_nano_route_and_lat_t1`（Router+Top10+lat_down 1起動化）・`k_q8s_up_relu_q8_t1`（Up+ReLU²+Q8 1起動化）・`k_sum_rmsnorm_lat_q8`・`k_dsa_store_ln_t1` + `k_dsa_flash_q8_t1`（DSA 5→2起動・`expf` 256×削減）・MXFP4 v3（`HMUL2(*16384)` 全廃＋FP16 `act_h`＋単一常駐波グリッド）（`nano_trunk.cu`） | **70.69 tok/s** *(7T, s0)* (14.15 ms) | **+4.34** (-0.92 ms) | **42.70** *(7T, s0)* | 13.50 ms (-0.81) | 自己 `win` 32/32 KL **`7.66e-04`** / `pf` 32/32 KL `9.07e-04` | **採用（70突破）** |
| **変更6C (最終)** | `k_nano_route_and_lat_t1` の `route_gemv` 先行ブロック順入替（Top-10 と `lat_down` を55 SM並列重ね合わせ）＋ `steal=0/1/2` 全面対決の結果に基づき **`FNX_NANO_CPU_STEAL` 既定値を `2 → 1` へ更新**（`nano_trunk.cu`） | **70.72 tok/s** *(確定、C6C 70.83)* (`14.14 ms`) | **+0.03〜+0.14** *(GEN 256 では +3.29 vs s0)* | **42.96** | **13.59 ms** (`wall=13.61 ms`) | **公式 `win`/`pf`/fb 全 32/32 合格** | **最終採用** |

### 不採用・切り捨てた案（実測で劣化を確認）
- **CPU 16 スレッド SMT 実行** (`FNX_NANO_CPU_THREADS=16`): Zen 2 の SMT 競合で L1/帯域が崩壊し GEN 64 warm2 が `65.61 → 43.79 tok/s`（-21.8 tok/s）へ大幅悪化 → **不採用**（物理コア固定 7T 維持）。
- **`sh_dn` / `dense_dn` / `gdp_wo` / `dsa_wo` への `R=4` 適用**: ゼロスキップ負荷偏りおよび波数減少で計 `+0.29 ms` 悪化 → **不採用**（`sh_up`/`dense_up` のみ `R=4`、他は `R=2`）。
- **`lat_down` の分離 `cudaMemcpyAsync` D2H**: `0.38 + 0.17 = 0.55 ms` と直接ミラー書込みより `+0.07 ms` 遅く、`k_nano_route_and_lat_t1` 内の 192 個コアレス `float4` ミラー書込みへ統合して解消。
- **`FNX_NANO_CPU_STEAL=2` 既定維持**: GPU 影時間が `14.17 → 8.15 ms`（1層 0.29 ms）へ半減した現在、2件横取り（0.26 ms）は 0/1-miss 層でも CPU 露出と境界トークン揺らぎを増やす。`steal=1` が 0-miss 層のみ 1件（0.13 ms）を完全隠蔽で逃がし GEN 64 (`70.72` / `70.83`)・GEN 256 (`65.60` / `66.54`) 双方で最速・最安定となったため既定を `1` に変更。

---

## 4. VRAM 予算引き上げ（OOM 境界実測）と 10.5 vs 10.8 GiB 比較

変更1（`gdp_state` パック +36 MiB）、変更4A（FP16 Router +84 MiB）、変更5（`engine.cu` 未使用 Flash-Next バッファ・KV プール回収 ~115 MiB＋`nt.rows` 64→16 ~45 MiB）により、10.5 GiB 設定時の `nano_trunk` 初期化後空き VRAM は従来の約 220 MiB から **450 MiB** へ拡大しました。

| `FNX_NANO_TIER_VRAM_GIB` | VRAM 専門家スロット数 | weights 後空き | trunk init 後空き (`rows=16`) | 状態 | GEN 64 warm2 hit率 / tok/s | GEN 256 warm2 hit率 / tok/s |
|---:|---:|---:|---:|---|---|---|
| **10.5 GiB** *(標準)* | 3,373 / 20,480 | 590 MiB | **450 MiB** | 安全（余裕大） | 86.72% / **70.72 tok/s** | 82.09% / **65.60 tok/s** |
| **10.8 GiB** *(安全上限)* | 3,469 (+96) | 284 MiB | **144 MiB** | **安全動作** | **86.82%** / 70.25 tok/s *(cold hit +0.61pt)* | **82.37%** / 64.02 tok/s *(cold hit +0.78pt)* |
| **10.9 GiB** | 3,501 (+128) | 182 MiB | 42 MiB | 動作（余裕極小） | cold hit 74.69%（境界反転あり） | — |
| **11.0 GiB** | 3,533 (+160) | 80 MiB | OOM | `nano_trunk_ensure` で OOM | — | — |
| **11.1 GiB** | 3,565 (+192) | OOM | — | 重みロード時 `cudaMalloc` OOM | — | — |

- **結論**: P100 16GB・4K コンテキストにおける物理 OOM 境界は **10.9〜11.0 GiB の間**、安全上限は **10.8 GiB（空き 144 MiB）** です。既定の 10.5 GiB でも十分な余裕（450 MiB）があり、実測 tok/s も 10.5 GiB が僅差で優位（10.8 GiB は cold / 長文のヒット率改善と引き換えに SSD 境界 miss の揺らぎで微差）だったため、既定の運用推奨は **10.5 GiB（長文・新規話題重視時は 10.8 GiB まで安全拡張可能）** とします。

---

## 5. `prof` 内訳の変化（ベースライン vs 最終確定値）

### 5.1 従来プロファイラ（`FNX_NANO_PROF=1`、GEN 64×2 warm2 = `2*p128 - p64`、ms/tok）

| カテゴリ | ベースライン (P13再現) | フェーズ15 最終確定 | 差分 | 備考 |
|---|---:|---:|---:|---|
| **`attn`** | 9.20 | **5.35** | **-3.85 (-41.8%)** | P12 の「9.20 は帯域下限」を覆し大幅短縮（`k_delta` スピル解消・6投影融合・DSA FlashQ8） |
| **`sum_a`** | 0.38 | **0.00** | **-0.38 (-100%)** | `NCARD==1` D2D コピー全廃 |
| **`route`** | 1.55 | **0.87** | **-0.68 (-43.9%)** | FP16 Router＋Router/Top10/lat_down 単一起動融合 |
| **`cpu`** *(ミスCPU計算)* | 9.85 | **6.06** | **-3.79 (-38.5%)** | AVX2 4行疎クォータ特殊化（0.131 ms/exp）＋ `steal=1` |
| **`exp`** *(同期込)* | 10.74 | **6.90** | **-3.84 (-35.8%)** | GPU hit experts 半減＋CPU短縮 |
| **`moe_rest`** | 3.70 | **2.92** | **-0.78 (-21.1%)** | HC/ReLU²/Q8 融合＋ゼロスキップ＋16レーン `latent_up` |
| **`head`** | 1.49 | **1.49** | 0.00 | 既に 574–578 GB/s（P100 HBM2 物理天井） |
| `tot` *(prof1 同期込)* | 27.04 | **17.53** | **-9.51 (-35.2%)** | *(参考：plain 実測は 21.76 → **14.14 ms/tok**)* |

### 5.2 非破壊イベント X 線プロファイラ（`FNX_NANO_PROF=2`、GEN 64×2 warm2、ms/tok）

| 大分類 / サブ項目 | ベースライン `prof2` | 最終確定 `prof2` | 差分 (ms) | 実効帯域 / 主な改善要因 |
|---|---:|---:|---:|---|
| **GPU 合計 (`sum_cats`)** | **22.09** | **13.59** | **-8.50 (-38.5%)** | |
| ├ `gdp_delta` | 2.07 | **0.29** | **-1.78** | 512 B スタックスピル解消・完全レジスタ化 |
| ├ `gdp_qkv + ab + gate + quant` | 4.49 | **3.52** | **-0.97** | 6投影単一起動・単一セグメント (**550 GB/s = 天井の 96%**) |
| ├ `gdp_pre + gdp_post + gdp_wo` | 1.35 | **0.91** | **-0.44** | 4→1 融合＋`gate_q8` 融合＋波数最適化 |
| ├ `dsa_qkv + dsa_core + dsa_wo` | 1.04 | **0.65** | **-0.39** | 5→2 融合・FlashQ8 (`dsa_core` 0.32→0.14 ms) |
| ├ `sum_a` | 0.17 | **0.00** | **-0.17** | 1枚時完全撤去 |
| ├ `exp_up + exp_dn` *(GPU hits)* | 4.61 | **2.24** | **-2.37 (-51.4%)** | IEEE-754 E2M1→FP16・`wbuf` 撤去直接 `__ldg`・FP16 `act_h`・ゼロ32blkスキップ |
| ├ `sh_up + sh_dn + dense_up + dn` | 2.79 | **2.44** | **-0.35** | `Up+ReLU²+Q8` 単一起動融合＋ゼロスキップ |
| ├ `route_gemv + topk + lat_down + d2h` | 1.47 | **0.74** | **-0.73 (-49.7%)** | FP16 Router＋3段単一起動融合＋`float4` ミラー直書き |
| ├ `hc_moe_r + hc_attn_r + hc_attn_w + hc_ffn_r + hc_ffn_w` | 1.68 | **0.74** | **-0.94 (-56.0%)** | `float4` ベクトル化 HC＋Q8 融合 |
| ├ `cpu_h2d_sum + moe_post` | 0.92 | **0.58** | **-0.34** | zero-copy mapped 読出し＋`sum+RMSNorm+Q8` 融合＋16レーン `latent_up` |
| └ `head` | 1.49 | **1.48** | -0.01 | **578 GB/s（P100 HBM2 天井到達）** |
| **CPU / 重ね合わせ指標** | | | | |
| ├ `cpu_run` (CPU ミス実行合計) | 9.38 | **6.14** | **-3.24** | 疎クォータ AVX2 (0.131 ms/exp)＋`steal=1` |
| ├ `gpu_shadow` (隠蔽可能 GPU 影時間) | 14.17 | **8.15** | -6.02 | GPU 高速化により影時間が大幅縮小 |
| └ `cpu_exposed` (GPU を待たせた CPU 露出) | 0.45 *(2.9層)* | **1.11** *(6.2層)* | +0.66 | 3+ miss 層が露出（cold では 4.73 ms / 14.5層） |

---

## 6. 照合結果（自己ベースラインおよび公式 llama.cpp 参照）

全 6 経路（自己 3 経路＋公式 3 経路）において **top-1 32/32 完全一致** で合格しました（`final_out.txt`）。

| 照合区分 | 参照先 | 経路・条件 | top-1 | KL 平均 | KL 中央値 | KL 最大 (p99) | top-10 一致 | 判定 |
|---|---|---|---:|---:|---:|---:|---:|---|
| **公式 llama.cpp** | `ref_mxfp4.lgr` | **標準採用 `win`** (`slru, cpu_miss=1, steal=1`) | **32/32** | **`1.33e-03`** | `4.25e-04` | `8.06e-03` | **9.81** | **合格（P13 `1.72e-03` より良好）** |
| **公式 llama.cpp** | `ref_mxfp4.lgr` | **標準採用 `pf`** (`FNX_PREFILL=1`) | **32/32** | **`1.94e-03`** | `4.88e-04` | `1.04e-02` | **9.62** | **合格** |
| **公式 llama.cpp** | `ref_mxfp4.lgr` | **フォールバック `win`** (`clock, cpu_miss=0`) | **32/32** | **`2.89e-03`** | `4.55e-04` | `4.35e-02` | **9.84** | **合格** |
| 自己ベースライン | P12 `out_base_win.lgr` | 標準採用 `win` (SSD MXFP4) | **32/32** | `6.39e-04` | `6.07e-05` | `6.57e-03` | 9.69 | **合格** |
| 自己ベースライン | P12 `out_base_pf.lgr` | 標準採用 `pf` (SSD MXFP4) | **32/32** | `5.52e-04` | `1.57e-04` | `8.14e-03` | 9.69 | **合格** |
| 自己ベースライン | P12 `out_base_win.lgr` | フォールバック `win` (`clock, cpu_miss=0`) | **32/32** | `9.65e-04` | `1.20e-04` | `8.40e-03` | 9.72 | **合格** |

※ 全検証終了後の `nvidia-smi` にて GPU 1 = `9 MiB`・GPU 2 = `9 MiB`（完全解放）を確認済。

---

## 7. 50 tok/s との距離、および 100 tok/s（10.00 ms/tok）への残りの壁の内訳

- **50 tok/s との距離**:
  - GEN 64 warm2: **70.72 tok/s**（目標 50 比 **+20.72 tok/s / +41.4% 超過**）
  - GEN 256 warm2: **65.60 tok/s**（**+15.60 tok/s / +31.2% 超過**）
  - GEN 512 warm2: **62.33 tok/s**（**+12.33 tok/s / +24.7% 超過**）

- **100 tok/s（`10.00 ms/tok`）への残りの壁（物理計算に基づく精密分解）**:
  現在値 `14.14 ms/tok` と `10.00 ms/tok` の差は **`4.14 ms/tok`** ですが、P100 16GB（HBM2 574 GB/s）＋ DDR4-2133（34.13 GB/s）上での物理下限を分解すると以下の通りになります：

| 壁の区分 | 現在の所要時間 (warm2) | 物理理論下限 | 残るギャップ / 削減可能性 | 支配要因 |
|---|---:|---:|---:|---|
| **① P100 HBM2 帯域の壁（総読出 ~5.26 GB/tok）** | — | **9.16 ms** *(109.2 tok/s 天井)* | **物理的下限（削減不可）** | `gdp_qkv` 1.94 GB (3.37 ms) + `head` 0.86 GB (1.49 ms) + `exp_hits` 0.74 GB (1.29 ms) + `shared` 0.71 GB (1.24 ms) + `dense/wo/route/state` 1.01 GB (1.77 ms)。すべてを 574 GB/s 100% で回しても 9.16 ms が絶対下限。 |
| **② GPU 演算・帯域効率ギャップ** | 12.04 ms *(matmuls + state)* | 9.16 ms | **~2.88 ms** *(現実的に回収可能 ~0.6〜1.0 ms)* | `exp_up+dn` (2.24 vs 1.29 ms: stride-17 `LDG.32` と FP4 展開)、`sh_up+dn` (1.79 vs 1.24 ms)、`route+lat` (1.03 vs 0.40 ms)、`wo/dsa` (1.04 vs 0.67 ms)。小行列のウェーブ端数・起動間ドレインが残存。 |
| **③ 非行列 GPU 演算＋起動オーバーヘッド** | **1.55 ms** | ~0.8 ms | **~0.75 ms** | HC (0.74) + GDP pre/post (0.38) + DSA core (0.14) + sum/RMSNorm (0.29)。40 層合計 ~430 起動（動的 CPU ミス同期があるため単一 CUDA Graph 化不可）。 |
| **④ CPU ミス露出（DDR4-2133 の壁）** | **1.11 ms** *(GEN 64)* / ~2.5 ms *(GEN 256)* / 4.73 ms *(cold)* | **0.00 ms** *(VRAM 収容時)* | **1.11〜4.73 ms** | P100 16GB では専門家の 16.5% しか VRAM に載らず、ミス時は DDR4-2133（理論 34.13 GB/s、実測 25.4 GB/s 達成済）律速。3+ miss 層（CPU ≥ 0.39 ms vs GPU 影 0.29 ms）が必ず露出する。 |
| **⑤ 端数・SSD file miss** | ~0.2〜0.5 ms *(warm2)* | 0.00 ms | ~0.2 ms | 32 GiB RAM 溢れ時の SSD 読出し（1件 ~3〜5 ms）＋ `embed`/`argmax`。 |

### 100 tok/s 到達への結論
1. **現行ハード（P100 16GB + DDR4-2133）＋現行量子化（Dense Q8_0 / Expert MXFP4）＋通常 decode** の枠内では、HBM2 物理下限 `9.16 ms`＋非行列 GPU `~1.0 ms`＋DDR4-2133 CPU 露出 `~1.1 ms` により、**現実的な物理上限は ~75〜80 tok/s（12.5〜13.3 ms/tok）** であり、フェーズ15到達点 **70.72 tok/s** はその約 **90% 以上** をすでに引き出しています。
2. **100 tok/s を超えるために必要なブレークスルー** は以下のいずれか（または組合せ）です：
   - **密重みの低ビット化（Q8_0 → Q4_K / Q6_K）**: 現在 HBM2 読出 5.26 GB のうち **4.42 GB（84%）が Q8_0 密重み**（`gdp_qkv`, `head`, `shared`, `dense`, `wo`）。Q4 系化で HBM2 読出を半減させれば、帯域下限が `9.16 → ~5.3 ms` へ下がり、同時に浮いた ~2.0 GB の VRAM を専門家キャッシュへ回して CPU ミスも大幅削減できます（ただし別 GGUF 量子化が必要）。
   - **ハードウェア更新**: HBM2 帯域拡大（V100 900 GB/s / A100 1.5–2 TB/s）、大容量 VRAM（24–48 GB 以上で CPU ミス激減）、または高速ホストメモリ（DDR4-3600 / DDR5 で CPU ミス時間を半減）。
   - **投機的デコード（MTP / 軽量ドラフトモデル）**: Nano に MTP 重みが追加された場合、通常 decode の 1トークン帯域壁を並列検証で突破可能。

---

## 8. 変更ファイル一覧（作業コピー `C:\AI\strata-qwen4\src\Strata` 内のみ）

フェーズ15で編集したソースファイルは以下の 6 ファイルのみです：
- `engine/src/split/src/nano_trunk.cu`: `k_delta` 完全レジスタ化、`NCARD==1` `sum_a` 撤去、MXFP4 v1→v2→v3（IEEE-754 E2M1→FP16・直接 `__ldg`・FP16 `act_h`）、HC/GDP/MoE/DSA/Router の全 `T==1` メガ融合群、zero-copy mapped `pin_cpu_tmp_lat`、`nt.rows=16`、`FNX_NANO_PROF=2`、`FNX_NANO_CPU_STEAL` 既定値 `2 → 1`
- `engine/src/split/src/nano_trunk.cuh`: 2枚実験変更の撤去、`xq_xs` / `xq_xs_tq` / `xq_xs_td` 追加
- `engine/src/split/src/nano_cpu_moe.hpp`: AVX2 4行アンロール `up`（行間 `_MM_HINT_NTA`）＋ ReLU² 疎クォータ 15 通りコンパイル時特殊化 4行アンロール `down`（ビット厳密 FP32）
- `engine/src/split/src/engine.cu`: `FNX_NANO` 未使用 Flash-Next バッファおよび非アリーナ KV プールの `#if !FNX_NANO` 除外
- `engine/src/split/src/model.hpp`, `engine/src/split/src/model.cpp`: `L.gate_inp_f16`（`FNX_NANO_ROUTER_F16=1` 既定）によるルータ重み FP16 化（+84 MiB VRAM・帯域半減）

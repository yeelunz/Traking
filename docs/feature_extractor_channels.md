# Feature Extractor 完整通道定義文件

> 本文件完整列出所有 `tab_vX`（Tabular）與 `tsc_vX`（TSC 時間序列）特徵提取器中，**每一個通道 / Feature Key** 的定義與物理意義。
>
> 原始碼位於 `tracking/classification/feature_extractors/`

---

## 目錄

1. [版本總覽](#版本總覽)
2. [tab_v2](#tab_v2)
3. [tab_v2_extend](#tab_v2_extend)
4. [tsc_v2](#tsc_v2)
5. [tsc_v2_extend](#tsc_v2_extend)
6. [tab_v3_lite](#tab_v3_lite)
7. [tsc_v3_lite](#tsc_v3_lite)
8. [tab_v3_pro](#tab_v3_pro)
9. [tsc_v3_pro](#tsc_v3_pro)
10. [tab_v4](#tab_v4)
11. [tsc_v4](#tsc_v4)
12. [tab_v5](#tab_v5)
13. [tab_v5_lite](#tab_v5_lite)
14. [tab_v6](#tab_v6)
15. [tab_v6_lite](#tab_v6_lite)
16. [tab_v7 家族](#tab_v7-家族)
17. [tab_v8 家族](#tab_v8-家族)
18. [tsc_v5 家族](#tsc_v5-家族)

---

## 版本總覽

| 版本 | 類型 | 總維度 | 紋理來源 | 運動來源 | 物理單位 | 原始碼 |
|------|------|--------|----------|----------|----------|--------|
| tab_v2 | Tab | 132 D | ResNet-18 PCA 66D | 手工 31D | px | ext.py |
| tab_v2_extend | Tab | 180 D | ResNet-18 PCA 90D | 手工 31D | px | ext.py |
| tsc_v2 | TSC | 18ch × 256 = 4,608 D | ResNet-18 PCA 8ch | 幾何 10ch | px | ext.py |
| tsc_v2_extend | TSC | 24ch × 256 = 6,144 D | ResNet-18 PCA 8ch | 幾何+衍生 16ch | px | ext.py |
| tab_v3_lite | Tab | 33 D | GLCM 10D | 手工 13D | px | v3lite.py |
| tsc_v3_lite | TSC | 12ch × 256 = 3,072 D | GLCM 3ch | 運動+靜態 9ch | px | v3lite.py |
| tab_v3_pro | Tab | 33 D | ConvNeXt 10D | 手工 13D | px | v3pro.py |
| tsc_v3_pro | TSC | 12ch × 256 = 3,072 D | ConvNeXt 3ch | 同v3lite 9ch | px | v3pro_tsc.py |
| tab_v4 | Tab | 36 D | ConvNeXt 11D | 手工 15D | px | v4.py |
| tsc_v4 | TSC | 15ch × 256 = 3,840 D | ConvNeXt 5ch | 靜態+運動 10ch | **cm** | v4_tsc.py |
| tab_v5 | Tab | 33 D | ConvNeXt 11D | MOMENT 12D | px | v5.py |
| tab_v5_lite | Tab | 30 D | ConvNeXt 15D | MOMENT 15D | px | v5.py |
| tab_v6 | Tab | 33 D | ConvNeXt 11D | MOMENT 12D | **cm** | v6.py |
| tab_v6_lite | Tab | 30 D | ConvNeXt 15D | MOMENT 15D | **cm** | v6.py |
| tab_v7 子變體 | Tab | 8–16 D | 可選 | 可選 | **cm** | v7.py |
| tab_v8 | Tab | 18 D | ConvNeXt 8D | MOMENT mean/std 8D | **cm** | v8.py |
| tab_v8 子變體 | Tab | 2–18 D | 可選 | 可選 | **cm** | v8.py |
| tsc_v5 (full) | TSC | 6ch × 64/128/256 | ConvNeXt 3ch | 位移 2ch | **cm** | v5_tsc.py |
| tsc_v5 子變體 | TSC | 1–5ch × 64/128/256 | 可選 | 可選 | **cm** | v5_tsc.py |

---

## tab_v2

**檔案：** `ext.py` → `MotionTextureStaticFeatureExtractor`
**註冊名稱：** `tab_v2`
**總維度：** 31 + 35 + 66 = **132 D**
**紋理骨幹：** ResNet-18 (freeze)
**紋理取樣：** 首幀 + 末幀 masked ROI → 2×512 = 1,024 raw → PCA 66D

### Motion（31 D）— `MOTION_FEATURE_KEYS`

| # | Key | 說明 |
|---|-----|------|
| 0 | `num_points` | 偵測點數（樣本數量） |
| 1 | `duration_frames` | 持續幀數（末幀 − 首幀） |
| 2 | `displacement_x` | 淨 x 位移 (px)：末幀 cx − 首幀 cx |
| 3 | `displacement_y` | 淨 y 位移 (px)：末幀 cy − 首幀 cy |
| 4 | `net_displacement` | 淨位移量 (px)：√(dx² + dy²) |
| 5 | `span_x` | x 方向跨幅 (px)：max(cx) − min(cx) |
| 6 | `span_y` | y 方向跨幅 (px)：max(cy) − min(cy) |
| 7 | `path_length` | 路徑總長度 (px)：Σ step_dist |
| 8 | `straightness_ratio` | 直線度：net_disp / path_length |
| 9 | `mean_speed` | 平均速度 (px/frame) |
| 10 | `max_speed` | 最大速度 |
| 11 | `std_speed` | 速度標準差 |
| 12 | `median_speed` | 速度中位數 |
| 13 | `p95_speed` | 速度 95 百分位 |
| 14 | `p5_speed` | 速度 5 百分位 |
| 15 | `mean_acc` | 平均加速度大小 |
| 16 | `max_acc` | 最大加速度 |
| 17 | `std_acc` | 加速度標準差 |
| 18 | `mean_jerk` | 平均急動度 (jerk) |
| 19 | `max_jerk` | 最大急動度 |
| 20 | `std_jerk` | 急動度標準差 |
| 21 | `curvature_mean` | 平均曲率（離散近似：\|cross(v₁,v₂)\| / \|v₁\|³） |
| 22 | `curvature_std` | 曲率標準差 |
| 23 | `angular_change_mean` | 平均角度變化（相鄰速度向量夾角） |
| 24 | `angular_change_std` | 角度變化標準差 |
| 25 | `area_mean` | BBox 面積平均值 (px²) |
| 26 | `area_std` | BBox 面積標準差 |
| 27 | `area_range` | BBox 面積範圍 (max − min) |
| 28 | `area_change_mean` | 幀間面積變化量平均 |
| 29 | `area_change_std` | 幀間面積變化量標準差 |
| 30 | *(共 31 keys)* | *(索引 0–30)* |

### Static（35 D）— `CTS_STATIC_FEATURE_KEYS`

| # | Key | 說明 |
|---|-----|------|
| 0 | `cts_csa_min` | CSA（橫截面積）最小值 (px²) |
| 1 | `cts_csa_max` | CSA 最大值 |
| 2 | `cts_csa_mean` | CSA 平均值 |
| 3 | `cts_csa_std` | CSA 標準差 |
| 4 | `cts_csa_range` | CSA 範圍 (max − min) |
| 5 | `cts_csa_cv` | CSA 變異係數 (std / mean) |
| 6 | `cts_csa_first` | 首幀 CSA |
| 7 | `cts_csa_last` | 末幀 CSA |
| 8 | `cts_swelling_ratio` | 腫脹率 = max / min |
| 9 | `cts_flat_mean` | 扁平指數 (w/h) 平均值 |
| 10 | `cts_flat_std` | 扁平指數標準差 |
| 11 | `cts_flat_max` | 扁平指數最大值 |
| 12 | `cts_flat_min` | 扁平指數最小值 |
| 13 | `cts_circularity_first` | 首幀圓度 (4πA/P²) |
| 14 | `cts_circularity_last` | 末幀圓度 |
| 15 | `cts_circularity_mean` | 圓度平均值 |
| 16 | `cts_circularity_std` | 圓度標準差 |
| 17 | `cts_eq_diam_mean` | 等效直徑平均值 (px) |
| 18 | `cts_eq_diam_std` | 等效直徑標準差 |
| 19 | `cts_eq_diam_first` | 首幀等效直徑 |
| 20 | `cts_eq_diam_last` | 末幀等效直徑 |
| 21 | `cts_compact_mean` | 緊密度 (compactness) 平均值 |
| 22 | `cts_compact_std` | 緊密度標準差 |
| 23 | `cts_echo_mean_first` | 首幀 BBox patch 灰階均值（迴音強度） |
| 24 | `cts_echo_std_first` | 首幀 BBox patch 灰階標準差 |
| 25 | `cts_echo_mean_last` | 末幀 BBox patch 灰階均值 |
| 26 | `cts_echo_std_last` | 末幀 BBox patch 灰階標準差 |
| 27 | `cts_echo_delta` | 迴音變化 = echo_mean_last − echo_mean_first |
| 28 | `cts_nerve_net_disp` | 神經淨位移 (px)：Hampel+SG 平滑後末幀 − 首幀中心距離 |
| 29 | `cts_nerve_path_len` | 神經路徑長度 (px)：Σ step_dist（平滑後） |
| 30 | `cts_nerve_stability_x` | X 方向穩定性：中心 x 座標標準差 |
| 31 | `cts_nerve_stability_y` | Y 方向穩定性：中心 y 座標標準差 |
| 32 | `cts_aspect_first` | 首幀長寬比 w/h |
| 33 | `cts_aspect_last` | 末幀長寬比 w/h |
| 34 | *(共 35 keys)* | *(索引 0–34)* |

### Texture（66 D）— `mts_tex_pca_000` ~ `mts_tex_pca_065`

| # | Key 範圍 | 說明 |
|---|----------|------|
| 0–65 | `mts_tex_pca_000` ~ `mts_tex_pca_065` | ResNet-18 首末幀 ROI 嵌入 (2×512=1024D) 經 PCA 降維至 66D（= 31+35）|

---

## tab_v2_extend

**檔案：** `ext.py` → `MotionTextureStaticV2FeatureExtractor`
**註冊名稱：** `tab_v2_extend`
**總維度：** 31 + 59 + 90 = **180 D**
**紋理骨幹：** ResNet-18 (freeze)

### Motion（31 D）— 同 tab_v2

（與 tab_v2 完全相同的 31 個 MOTION_FEATURE_KEYS）

### Static（59 D）— `CTS_STATIC_V2_FEATURE_KEYS` = V1 35D + V2 24D

**V1 部分（35 D）：** 同 tab_v2 的 CTS_STATIC_FEATURE_KEYS。

**V2 額外部分（24 D）：** `CTS_STATIC_V2_EXTRA_KEYS`

| # | Key | 說明 |
|---|-----|------|
| 35 | `cts_csa_q25` | CSA 第 25 百分位 |
| 36 | `cts_csa_q75` | CSA 第 75 百分位 |
| 37 | `cts_csa_iqr` | CSA 四分位距 (Q75 − Q25) |
| 38 | `cts_csa_skew` | CSA 偏度 (skewness) |
| 39 | `cts_csa_kurt` | CSA 超額峰度 (excess kurtosis) |
| 40 | `cts_circ_q25` | 圓度第 25 百分位 |
| 41 | `cts_circ_q75` | 圓度第 75 百分位 |
| 42 | `cts_circ_iqr` | 圓度四分位距 |
| 43 | `cts_eq_diam_q25` | 等效直徑第 25 百分位 |
| 44 | `cts_eq_diam_q75` | 等效直徑第 75 百分位 |
| 45 | `cts_eq_diam_iqr` | 等效直徑四分位距 |
| 46 | `cts_flat_q25` | 扁平指數第 25 百分位 |
| 47 | `cts_flat_q75` | 扁平指數第 75 百分位 |
| 48 | `cts_flat_iqr` | 扁平指數四分位距 |
| 49 | `cts_csa_grad_mean` | CSA 時序梯度平均值（一階差分的均值） |
| 50 | `cts_csa_grad_std` | CSA 時序梯度標準差 |
| 51 | `cts_flat_grad_mean` | 扁平指數時序梯度平均值 |
| 52 | `cts_flat_grad_std` | 扁平指數時序梯度標準差 |
| 53 | `cts_disp_median_mean` | 與中位數位置的距離之平均 |
| 54 | `cts_disp_median_max` | 與中位數位置的距離之最大值 |
| 55 | `cts_temporal_energy` | 時序能量 = Σ(displacement²) |
| 56 | `cts_radial_range` | 徑向範圍 = max(disp) − min(disp) |
| 57 | `cts_mean_angular_change` | 平均角度變化（相鄰速度向量夾角均值） |
| 58 | `cts_path_efficiency` | 路徑效率 = net_disp / path_length |

### Texture（90 D）— `mts_tex_pca_000` ~ `mts_tex_pca_089`

| # | Key 範圍 | 說明 |
|---|----------|------|
| 0–89 | `mts_tex_pca_000` ~ `mts_tex_pca_089` | ResNet-18 PCA 降維至 90D（= 31 + 59） |

---

## tsc_v2

**檔案：** `ext.py` → `TimeSeriesFeatureExtractor`
**註冊名稱：** `tsc_v2`
**總維度：** 18 通道 × 256 步 = **4,608 D**
**紋理骨幹：** ResNet-18 (freeze)
**Flat key：** `ts_0000` ~ `ts_4607`

### 通道定義（18 通道）

| 通道 | 名稱 (TS_CHANNEL_KEYS) | 說明 |
|:----:|------------------------|------|
| 0 | `ts_cx` | 中心 x 座標 (raw px) |
| 1 | `ts_cy` | 中心 y 座標 (raw px) |
| 2 | `ts_bw` | BBox 寬度 (raw px) |
| 3 | `ts_bh` | BBox 高度 (raw px) |
| 4 | `ts_area` | BBox 面積 (raw px²) |
| 5 | `ts_seg_area` | 分割遮罩面積 (raw px²) |
| 6 | `ts_circularity` | 分割圓度 (4πA/P²) |
| 7 | `ts_eq_diam` | 等效直徑 (raw px) |
| 8 | `ts_speed` | 幀間中心速度 (raw px/frame)，從插值後中心重新衍生 |
| 9 | `ts_flat` | 扁平指數 w/h |
| 10 | `ts_tex_pca_0` | ResNet-18 紋理 PCA 通道 0 |
| 11 | `ts_tex_pca_1` | ResNet-18 紋理 PCA 通道 1 |
| 12 | `ts_tex_pca_2` | ResNet-18 紋理 PCA 通道 2 |
| 13 | `ts_tex_pca_3` | ResNet-18 紋理 PCA 通道 3 |
| 14 | `ts_tex_pca_4` | ResNet-18 紋理 PCA 通道 4 |
| 15 | `ts_tex_pca_5` | ResNet-18 紋理 PCA 通道 5 |
| 16 | `ts_tex_pca_6` | ResNet-18 紋理 PCA 通道 6 |
| 17 | `ts_tex_pca_7` | ResNet-18 紋理 PCA 通道 7 |

### 信號處理流程

1. **Pre-interpolation Hampel：** ch 0 (cx), 1 (cy), 6 (circularity), 7 (eq_diam) — 多尺度 Hampel 離群值去除
2. **Interpolation：** 全部通道（除 speed）使用 PCHIP 插值填補缺失幀
3. **Post-interpolation S-G：** ch 0 (cx), 1 (cy), 5 (seg_area), 6 (circularity), 7 (eq_diam) — 雙向 Savitzky-Golay 平滑
4. **Speed 重新衍生：** ch 8 從插值+平滑後的 cx, cy 重新計算
5. **Texture PCA：** ch 10–17 在 `finalize_batch` 中由 per-frame ResNet-18 512D 嵌入經 PCA 降維到 8D

---

## tsc_v2_extend

**檔案：** `ext.py` → `TimeSeriesV2FeatureExtractor`
**註冊名稱：** `tsc_v2_extend`
**總維度：** 24 通道 × 256 步 = **6,144 D**
**紋理骨幹：** ResNet-18 (freeze)
**Flat key：** `ts2_0000` ~ `ts2_6143`

### 通道定義（24 通道）

| 通道 | 名稱 (TS_CHANNEL_KEYS_V2) | 說明 |
|:----:|---------------------------|------|
| 0 | `ts_dx` | 相對於中位數的 x 位移 (px)：cx − median(cx) |
| 1 | `ts_dy` | 相對於中位數的 y 位移 (px)：cy − median(cy) |
| 2 | `ts_bw` | BBox 寬度 (px) |
| 3 | `ts_bh` | BBox 高度 (px) |
| 4 | `ts_area` | BBox 面積 (px²) |
| 5 | `ts_seg_area` | 分割遮罩面積 (px²) |
| 6 | `ts_circularity` | 分割圓度 |
| 7 | `ts_eq_diam` | 等效直徑 (px) |
| 8 | `ts_speed` | 幀間速度 (px/frame) |
| 9 | `ts_flat` | 扁平指數 w/h |
| 10 | `ts_accel` | 加速度大小 \|d(speed)/dt\| |
| 11 | `ts_heading_sin` | 速度向量方向角的 sin 值 |
| 12 | `ts_heading_cos` | 速度向量方向角的 cos 值 |
| 13 | `ts_d_area` | BBox 面積變化率 d(area)/dt |
| 14 | `ts_radial_dist` | 與中位數位置的徑向距離 √(dx² + dy²) |
| 15 | `ts_curvature` | 軌跡曲率代理值：\|cross(v_{t-1}, v_t)\| / (\|v_{t-1}\|·\|v_t\|) |
| 16 | `ts_tex_pca_0` | ResNet-18 紋理 PCA 通道 0 |
| 17 | `ts_tex_pca_1` | ResNet-18 紋理 PCA 通道 1 |
| 18 | `ts_tex_pca_2` | ResNet-18 紋理 PCA 通道 2 |
| 19 | `ts_tex_pca_3` | ResNet-18 紋理 PCA 通道 3 |
| 20 | `ts_tex_pca_4` | ResNet-18 紋理 PCA 通道 4 |
| 21 | `ts_tex_pca_5` | ResNet-18 紋理 PCA 通道 5 |
| 22 | `ts_tex_pca_6` | ResNet-18 紋理 PCA 通道 6 |
| 23 | `ts_tex_pca_7` | ResNet-18 紋理 PCA 通道 7 |

### 與 tsc_v2 的差異

- **ch 0–1：** 從絕對座標改為中位數相對位移（消除受試者間位置偏差）
- **ch 10–15：** 新增 6 個運動學衍生通道
- 信號處理流程同 tsc_v2

---

## tab_v3_lite

**檔案：** `v3lite.py` → `MotionStaticLiteFeatureExtractor`
**註冊名稱：** `tab_v3_lite`
**總維度：** 13 + 10 + 10 = **33 D**
**紋理：** GLCM 手工特徵（無深度學習、無 GPU 需求）
**設計哲學：** 無絕對位置特徵

### Motion（13 D）— `LITE_MOTION_KEYS`

| # | Key | 說明 |
|---|-----|------|
| 0 | `num_points` | 偵測點數 |
| 1 | `duration_frames` | 持續幀數 |
| 2 | `path_length` | 路徑總長度 (px) |
| 3 | `straightness_ratio` | 直線度 = net_disp / path_length |
| 4 | `mean_speed` | 平均速度 (px/frame) |
| 5 | `std_speed` | 速度標準差 |
| 6 | `median_speed` | 速度中位數 |
| 7 | `mean_acc` | 平均加速度 |
| 8 | `std_acc` | 加速度標準差 |
| 9 | `disp_median_mean` | 與中位數位置距離之平均 |
| 10 | `disp_median_std` | 與中位數位置距離之標準差 |
| 11 | `disp_median_max` | 與中位數位置距離之最大值 |
| 12 | `mean_heading_change` | 平均方向變化角 |

### Static（10 D）— `LITE_STATIC_KEYS`

| # | Key | 說明 |
|---|-----|------|
| 0 | `csa_mean` | CSA 平均值 (px²) |
| 1 | `csa_std` | CSA 標準差 |
| 2 | `csa_strain_rate` | CSA 應變率 = (max − min) / initial |
| 3 | `swelling_ratio` | 腫脹率 = max / initial |
| 4 | `eq_diam_mean` | 等效直徑平均 (px) |
| 5 | `eq_diam_strain_rate` | 等效直徑應變率 |
| 6 | `circularity_mean` | 圓度平均 |
| 7 | `circularity_std` | 圓度標準差 |
| 8 | `aspect_ratio_mean` | 長寬比 (w/h) 平均 |
| 9 | `aspect_ratio_std` | 長寬比標準差 |

### Texture（10 D）— `LITE_TEXTURE_KEYS`

| # | Key | 說明 |
|---|-----|------|
| 0 | `tex_glcm_contrast_mean` | GLCM 對比度均值（跨多幀） |
| 1 | `tex_glcm_contrast_std` | GLCM 對比度標準差 |
| 2 | `tex_glcm_homogeneity_mean` | GLCM 同質性均值 |
| 3 | `tex_glcm_homogeneity_std` | GLCM 同質性標準差 |
| 4 | `tex_glcm_energy_mean` | GLCM 能量均值 |
| 5 | `tex_glcm_correlation_mean` | GLCM 相關性均值 |
| 6 | `tex_gray_mean` | 灰階均值（跨多幀） |
| 7 | `tex_gray_std` | 灰階標準差 |
| 8 | `tex_grad_mean` | Sobel 梯度均值 |
| 9 | `tex_grad_std` | Sobel 梯度標準差 |

---

## tsc_v3_lite

**檔案：** `v3lite.py` → `TimeSeriesV3LiteFeatureExtractor`
**註冊名稱：** `tsc_v3_lite`
**總維度：** 12 通道 × 256 步 = **3,072 D**
**紋理：** GLCM 手工（per-frame 即時計算，非深度學習）

### 通道定義（12 通道）— `TS_LITE_CHANNEL_KEYS`

| 通道 | 名稱 | 類別 | 說明 |
|:----:|------|:----:|------|
| 0 | `ts_speed` | Motion | 幀間速度 (px/frame) |
| 1 | `ts_accel` | Motion | 加速度大小 (px/frame²) |
| 2 | `ts_dx_median` | Motion | 相對中位數的 x 位移 (px) |
| 3 | `ts_dy_median` | Motion | 相對中位數的 y 位移 (px) |
| 4 | `ts_heading_sin` | Motion | sin(移動方向角) |
| 5 | `ts_heading_cos` | Motion | cos(移動方向角) |
| 6 | `ts_csa_norm` | Static | 分割 CSA (raw px²) |
| 7 | `ts_eq_diam_norm` | Static | 等效直徑 (raw px) |
| 8 | `ts_aspect_ratio` | Static | 長寬比 w/h |
| 9 | `ts_glcm_contrast` | Texture | per-frame GLCM 對比度 |
| 10 | `ts_glcm_homogeneity` | Texture | per-frame GLCM 同質性 |
| 11 | `ts_gray_mean` | Texture | per-frame 灰階均值 |

### 信號處理流程

1. **Pre-interpolation Hampel：** cx, cy, csa, eq_diam — 多尺度 Hampel
2. **Interpolation：** PCHIP 插值填補缺失幀
3. **Post-interpolation S-G：** cx, cy, csa, eq_diam, 紋理通道 — 雙向 S-G 平滑
4. **Speed/Accel 重新衍生：** 從插值後的 cx, cy 計算

---

## tab_v3_pro

**檔案：** `v3pro.py` → `MotionStaticV3ProFeatureExtractor`
**註冊名稱：** `tab_v3_pro`
**總維度：** 13 + 10 + 10 = **33 D**（texture_dim 預設為 10，可配置）
**紋理骨幹：** ConvNeXt-Tiny
**紋理取樣：** Top-5 信心幀 → score-weighted pooling → PCA/投影 10D

### Motion（13 D）— 同 tab_v3_lite `LITE_MOTION_KEYS`

| # | Key | 說明 |
|---|-----|------|
| 0 | `num_points` | 偵測點數 |
| 1 | `duration_frames` | 持續幀數 |
| 2 | `path_length` | 路徑總長度 |
| 3 | `straightness_ratio` | 直線度 |
| 4 | `mean_speed` | 平均速度 |
| 5 | `std_speed` | 速度標準差 |
| 6 | `median_speed` | 速度中位數 |
| 7 | `mean_acc` | 平均加速度 |
| 8 | `std_acc` | 加速度標準差 |
| 9 | `disp_median_mean` | 中位數位移平均 |
| 10 | `disp_median_std` | 中位數位移標準差 |
| 11 | `disp_median_max` | 中位數位移最大 |
| 12 | `mean_heading_change` | 平均方向變化 |

### Static（10 D）— 同 tab_v3_lite `LITE_STATIC_KEYS`

| # | Key | 說明 |
|---|-----|------|
| 0 | `csa_mean` | CSA 平均值 |
| 1 | `csa_std` | CSA 標準差 |
| 2 | `csa_strain_rate` | CSA 應變率 |
| 3 | `swelling_ratio` | 腫脹率 |
| 4 | `eq_diam_mean` | 等效直徑平均 |
| 5 | `eq_diam_strain_rate` | 等效直徑應變率 |
| 6 | `circularity_mean` | 圓度平均 |
| 7 | `circularity_std` | 圓度標準差 |
| 8 | `aspect_ratio_mean` | 長寬比平均 |
| 9 | `aspect_ratio_std` | 長寬比標準差 |

### Texture（10 D）— `cnn_features_00` ~ `cnn_features_09`

| # | Key | 說明 |
|---|-----|------|
| 0 | `cnn_features_00` | ConvNeXt-Tiny 深度紋理投影維度 0 |
| 1 | `cnn_features_01` | ConvNeXt-Tiny 深度紋理投影維度 1 |
| 2 | `cnn_features_02` | ConvNeXt-Tiny 深度紋理投影維度 2 |
| 3 | `cnn_features_03` | ConvNeXt-Tiny 深度紋理投影維度 3 |
| 4 | `cnn_features_04` | ConvNeXt-Tiny 深度紋理投影維度 4 |
| 5 | `cnn_features_05` | ConvNeXt-Tiny 深度紋理投影維度 5 |
| 6 | `cnn_features_06` | ConvNeXt-Tiny 深度紋理投影維度 6 |
| 7 | `cnn_features_07` | ConvNeXt-Tiny 深度紋理投影維度 7 |
| 8 | `cnn_features_08` | ConvNeXt-Tiny 深度紋理投影維度 8 |
| 9 | `cnn_features_09` | ConvNeXt-Tiny 深度紋理投影維度 9 |

---

## tsc_v3_pro

**檔案：** `v3pro_tsc.py` → `TimeSeriesV3ProFeatureExtractor`
**註冊名稱：** `tsc_v3_pro`
**總維度：** 12 通道 × 256 步 = **3,072 D**
**紋理骨幹：** ConvNeXt-Tiny

### 通道定義（12 通道）

| 通道 | 名稱 | 類別 | 說明 |
|:----:|------|:----:|------|
| 0 | `ts_speed` | Motion | 幀間速度 (px/frame) |
| 1 | `ts_accel` | Motion | 加速度大小 |
| 2 | `ts_dx_median` | Motion | 相對中位數 x 位移 |
| 3 | `ts_dy_median` | Motion | 相對中位數 y 位移 |
| 4 | `ts_heading_sin` | Motion | sin(方向角) |
| 5 | `ts_heading_cos` | Motion | cos(方向角) |
| 6 | `ts_csa_norm` | Static | CSA (px²) |
| 7 | `ts_eq_diam_norm` | Static | 等效直徑 (px) |
| 8 | `ts_aspect_ratio` | Static | 長寬比 w/h |
| 9 | deep_tex_0 | Texture | ConvNeXt PCA/投影 通道 0 |
| 10 | deep_tex_1 | Texture | ConvNeXt PCA/投影 通道 1 |
| 11 | deep_tex_2 | Texture | ConvNeXt PCA/投影 通道 2 |

**與 tsc_v3_lite 的差異：** ch 9–11 從 GLCM 手工紋理替換為 ConvNeXt 深度紋理（3 通道 PCA/投影）

---

## tab_v4

**檔案：** `v4.py` → `MotionStaticV4FeatureExtractor`
**註冊名稱：** `tab_v4`
**總維度：** 15 + 10 + 11 = **36 D**
**紋理骨幹：** ConvNeXt-Tiny
**紋理取樣：** Top-5 信心幀 → score-weighted pooling → PCA/投影 11D

### Motion（15 D）— `TAB_V4_MOTION_KEYS`

| # | Key | 說明 |
|---|-----|------|
| 0 | `duration` | 持續幀數（末幀 − 首幀） |
| 1 | `path_length` | 路徑總長度 (px) |
| 2 | `straightness` | 直線度 = net_disp / path_length |
| 3 | `speed_mean` | 平均速度 (px/frame) |
| 4 | `speed_std` | 速度標準差 |
| 5 | `acc_mean` | 平均加速度 |
| 6 | `acc_std` | 加速度標準差 |
| 7 | `disp_mean` | 相對中位數位移平均（以初始等效直徑歸一化） |
| 8 | `disp_std` | 相對中位數位移標準差 |
| 9 | `disp_max` | 相對中位數位移最大值 |
| 10 | `heading_change_mean` | 平均方向變化角 |
| 11 | `heading_change_std` | 方向變化角標準差 |
| 12 | `curve_amplitude` | 曲線振幅（二次多項式擬合殘差累積最大值） |
| 13 | `curve_curvature` | 平均曲率（二次多項式曲率公式） |
| 14 | `curve_fit_r2` | 二次多項式擬合 R² |

### Static（10 D）— `TAB_V4_STATIC_KEYS`

| # | Key | 說明 |
|---|-----|------|
| 0 | `csa_mean` | CSA 平均值 (px²) |
| 1 | `csa_std` | CSA 標準差 |
| 2 | `csa_strain` | CSA 應變 = (max − min) / initial |
| 3 | `swelling_ratio` | 腫脹率 = max / initial |
| 4 | `eq_diam_mean` | 等效直徑平均 (px) |
| 5 | `eq_diam_strain` | 等效直徑應變 |
| 6 | `circularity_mean` | 圓度平均 |
| 7 | `circularity_std` | 圓度標準差 |
| 8 | `aspect_ratio_mean` | 長寬比平均 |
| 9 | `aspect_ratio_std` | 長寬比標準差 |

### Texture（11 D）— `cnn_features_00` ~ `cnn_features_10`

| # | Key | 說明 |
|---|-----|------|
| 0 | `cnn_features_00` | ConvNeXt-Tiny 深度紋理投影維度 0 |
| 1 | `cnn_features_01` | ConvNeXt-Tiny 深度紋理投影維度 1 |
| 2 | `cnn_features_02` | ConvNeXt-Tiny 深度紋理投影維度 2 |
| 3 | `cnn_features_03` | ConvNeXt-Tiny 深度紋理投影維度 3 |
| 4 | `cnn_features_04` | ConvNeXt-Tiny 深度紋理投影維度 4 |
| 5 | `cnn_features_05` | ConvNeXt-Tiny 深度紋理投影維度 5 |
| 6 | `cnn_features_06` | ConvNeXt-Tiny 深度紋理投影維度 6 |
| 7 | `cnn_features_07` | ConvNeXt-Tiny 深度紋理投影維度 7 |
| 8 | `cnn_features_08` | ConvNeXt-Tiny 深度紋理投影維度 8 |
| 9 | `cnn_features_09` | ConvNeXt-Tiny 深度紋理投影維度 9 |
| 10 | `cnn_features_10` | ConvNeXt-Tiny 深度紋理投影維度 10 |

---

## tsc_v4

**檔案：** `v4_tsc.py` → `TimeSeriesV4FeatureExtractor`
**註冊名稱：** `tsc_v4`, `tsc_latest`
**總維度：** 15 通道 × 256 步 = **3,840 D**
**紋理骨幹：** ConvNeXt-Tiny
**⚠️ 物理單位：** 像素值通過 depth scale 轉換為 **cm**
**Flat key：** `tsv4_0000` ~ `tsv4_3839`

### 通道定義（15 通道）

| 通道 | 名稱 | 類別 | 說明 |
|:----:|------|:----:|------|
| 0 | `csa_t` | Static | 橫截面積 CSA (cm²) — per-frame |
| 1 | `eq_diam_t` | Static | 等效直徑 (cm) — per-frame |
| 2 | `circularity_t` | Static | 圓度 (4πA/P²) — per-frame |
| 3 | `aspect_ratio_t` | Static | 長寬比 w/h — per-frame |
| 4 | `speed` | Motion | 幀間速度 (cm/frame) |
| 5 | `accel` | Motion | 加速度大小 (cm/frame²) |
| 6 | `displacement_x` | Motion | 相對中位數的 x 位移 (cm) |
| 7 | `displacement_y` | Motion | 相對中位數的 y 位移 (cm) |
| 8 | `heading_sin` | Motion | sin(速度向量方向角) |
| 9 | `heading_cos` | Motion | cos(速度向量方向角) |
| 10 | `deep_features_1` | Texture | ConvNeXt PCA/投影 通道 0 |
| 11 | `deep_features_2` | Texture | ConvNeXt PCA/投影 通道 1 |
| 12 | `deep_features_3` | Texture | ConvNeXt PCA/投影 通道 2 |
| 13 | `deep_features_4` | Texture | ConvNeXt PCA/投影 通道 3 |
| 14 | `deep_features_5` | Texture | ConvNeXt PCA/投影 通道 4 |

### 信號處理流程

1. **Depth scale 轉換：** 所有 px 值透過 `resolve_depth_scale_for_video` → `scale_predictions_to_cm` 轉為 cm
2. **Pre-interpolation Hampel：** cx, cy, csa, eq_diam, circularity, aspect_ratio
3. **Interpolation：** PCHIP 插值
4. **Post-interpolation S-G：** cx, cy, csa, eq_diam, circularity, aspect_ratio
5. **Speed/Accel/Disp 衍生：** 從平滑後 cx, cy 計算
6. **Texture：** ch 10–14 在 `finalize_batch` 由 ConvNeXt per-frame 嵌入 PCA 到 5D

---

## tab_v5

**檔案：** `v5.py` → `MotionStaticV5FeatureExtractor`
**註冊名稱：** `tab_v5`
**總維度：** 12 + 10 + 11 = **33 D**
**紋理骨幹：** ConvNeXt-Tiny
**運動骨幹：** MOMENT Foundation Model (AutonLab/MOMENT-1-base)

### Motion（12 D）— `TAB_V5_MOTION_KEYS`

| # | Key | 說明 |
|---|-----|------|
| 0 | `moment_motion_00` | MOMENT FM 嵌入 PCA/投影維度 0 |
| 1 | `moment_motion_01` | MOMENT FM 嵌入 PCA/投影維度 1 |
| 2 | `moment_motion_02` | MOMENT FM 嵌入 PCA/投影維度 2 |
| 3 | `moment_motion_03` | MOMENT FM 嵌入 PCA/投影維度 3 |
| 4 | `moment_motion_04` | MOMENT FM 嵌入 PCA/投影維度 4 |
| 5 | `moment_motion_05` | MOMENT FM 嵌入 PCA/投影維度 5 |
| 6 | `moment_motion_06` | MOMENT FM 嵌入 PCA/投影維度 6 |
| 7 | `moment_motion_07` | MOMENT FM 嵌入 PCA/投影維度 7 |
| 8 | `moment_motion_08` | MOMENT FM 嵌入 PCA/投影維度 8 |
| 9 | `moment_motion_09` | MOMENT FM 嵌入 PCA/投影維度 9 |
| 10 | `moment_motion_10` | MOMENT FM 嵌入 PCA/投影維度 10 |
| 11 | `moment_motion_11` | MOMENT FM 嵌入 PCA/投影維度 11 |

**MOMENT 運動特徵流程：**
1. 軌跡重采樣到 256 步 (PCHIP 插值 + 可選 S-G 平滑)
2. 計算 step-wise displacement → (dx, dy)，形狀 = (2, 256)
3. MOMENT FM embedding（task=embedding, reduction=none）
4. 嵌入向量 mean pooling → 單一向量
5. motion_mode=freeze: 全批次 PCA → 12D
6. motion_mode=pretrain: 預訓練投影層 → 12D

### Static（10 D）— `TAB_V5_STATIC_KEYS`（同 `TAB_V4_STATIC_KEYS`）

| # | Key | 說明 |
|---|-----|------|
| 0 | `csa_mean` | CSA 平均值 (px²) |
| 1 | `csa_std` | CSA 標準差 |
| 2 | `csa_strain` | CSA 應變 |
| 3 | `swelling_ratio` | 腫脹率 |
| 4 | `eq_diam_mean` | 等效直徑平均 |
| 5 | `eq_diam_strain` | 等效直徑應變 |
| 6 | `circularity_mean` | 圓度平均 |
| 7 | `circularity_std` | 圓度標準差 |
| 8 | `aspect_ratio_mean` | 長寬比平均 |
| 9 | `aspect_ratio_std` | 長寬比標準差 |

### Texture（11 D）— `cnn_features_00` ~ `cnn_features_10`

| # | Key | 說明 |
|---|-----|------|
| 0 | `cnn_features_00` | ConvNeXt-Tiny PCA/投影維度 0 |
| 1 | `cnn_features_01` | ConvNeXt-Tiny PCA/投影維度 1 |
| 2 | `cnn_features_02` | ConvNeXt-Tiny PCA/投影維度 2 |
| 3 | `cnn_features_03` | ConvNeXt-Tiny PCA/投影維度 3 |
| 4 | `cnn_features_04` | ConvNeXt-Tiny PCA/投影維度 4 |
| 5 | `cnn_features_05` | ConvNeXt-Tiny PCA/投影維度 5 |
| 6 | `cnn_features_06` | ConvNeXt-Tiny PCA/投影維度 6 |
| 7 | `cnn_features_07` | ConvNeXt-Tiny PCA/投影維度 7 |
| 8 | `cnn_features_08` | ConvNeXt-Tiny PCA/投影維度 8 |
| 9 | `cnn_features_09` | ConvNeXt-Tiny PCA/投影維度 9 |
| 10 | `cnn_features_10` | ConvNeXt-Tiny PCA/投影維度 10 |

---

## tab_v5_lite

**檔案：** `v5.py` → `MotionStaticV5LiteFeatureExtractor`
**註冊名稱：** `tab_v5_lite`
**總維度：** 15 + 0 + 15 = **30 D**
**紋理骨幹：** ConvNeXt-Tiny
**運動骨幹：** MOMENT Foundation Model
**⚠️ 無 Static 區塊**

### Motion（15 D）— `TAB_V5_LITE_MOTION_KEYS`

| # | Key | 說明 |
|---|-----|------|
| 0 | `moment_motion_00` | MOMENT FM 嵌入 PCA/投影維度 0 |
| 1 | `moment_motion_01` | MOMENT FM 嵌入 PCA/投影維度 1 |
| 2 | `moment_motion_02` | MOMENT FM 嵌入 PCA/投影維度 2 |
| 3 | `moment_motion_03` | MOMENT FM 嵌入 PCA/投影維度 3 |
| 4 | `moment_motion_04` | MOMENT FM 嵌入 PCA/投影維度 4 |
| 5 | `moment_motion_05` | MOMENT FM 嵌入 PCA/投影維度 5 |
| 6 | `moment_motion_06` | MOMENT FM 嵌入 PCA/投影維度 6 |
| 7 | `moment_motion_07` | MOMENT FM 嵌入 PCA/投影維度 7 |
| 8 | `moment_motion_08` | MOMENT FM 嵌入 PCA/投影維度 8 |
| 9 | `moment_motion_09` | MOMENT FM 嵌入 PCA/投影維度 9 |
| 10 | `moment_motion_10` | MOMENT FM 嵌入 PCA/投影維度 10 |
| 11 | `moment_motion_11` | MOMENT FM 嵌入 PCA/投影維度 11 |
| 12 | `moment_motion_12` | MOMENT FM 嵌入 PCA/投影維度 12 |
| 13 | `moment_motion_13` | MOMENT FM 嵌入 PCA/投影維度 13 |
| 14 | `moment_motion_14` | MOMENT FM 嵌入 PCA/投影維度 14 |

### Static — 無

### Texture（15 D）— `cnn_features_00` ~ `cnn_features_14`

| # | Key | 說明 |
|---|-----|------|
| 0 | `cnn_features_00` | ConvNeXt-Tiny PCA/投影維度 0 |
| 1 | `cnn_features_01` | ConvNeXt-Tiny PCA/投影維度 1 |
| 2 | `cnn_features_02` | ConvNeXt-Tiny PCA/投影維度 2 |
| 3 | `cnn_features_03` | ConvNeXt-Tiny PCA/投影維度 3 |
| 4 | `cnn_features_04` | ConvNeXt-Tiny PCA/投影維度 4 |
| 5 | `cnn_features_05` | ConvNeXt-Tiny PCA/投影維度 5 |
| 6 | `cnn_features_06` | ConvNeXt-Tiny PCA/投影維度 6 |
| 7 | `cnn_features_07` | ConvNeXt-Tiny PCA/投影維度 7 |
| 8 | `cnn_features_08` | ConvNeXt-Tiny PCA/投影維度 8 |
| 9 | `cnn_features_09` | ConvNeXt-Tiny PCA/投影維度 9 |
| 10 | `cnn_features_10` | ConvNeXt-Tiny PCA/投影維度 10 |
| 11 | `cnn_features_11` | ConvNeXt-Tiny PCA/投影維度 11 |
| 12 | `cnn_features_12` | ConvNeXt-Tiny PCA/投影維度 12 |
| 13 | `cnn_features_13` | ConvNeXt-Tiny PCA/投影維度 13 |
| 14 | `cnn_features_14` | ConvNeXt-Tiny PCA/投影維度 14 |

---

## tab_v6

**檔案：** `v6.py` → `MotionStaticV6FeatureExtractor`
**註冊名稱：** `tab_v6`
**總維度：** 12 + 10 + 11 = **33 D**（同 tab_v5）
**繼承自：** `MotionStaticV5FeatureExtractor`
**紋理骨幹：** ConvNeXt-Tiny
**運動骨幹：** MOMENT Foundation Model
**⚠️ 物理單位：** **cm**（depth scale 自動估計 + 驗證規則）

### Motion（12 D）— 同 tab_v5 `moment_motion_00` ~ `moment_motion_11`

| # | Key | 說明 |
|---|-----|------|
| 0 | `moment_motion_00` | MOMENT FM 嵌入 PCA/投影維度 0（位移輸入已轉為 cm） |
| 1 | `moment_motion_01` | MOMENT FM 嵌入 PCA/投影維度 1 |
| 2 | `moment_motion_02` | MOMENT FM 嵌入 PCA/投影維度 2 |
| 3 | `moment_motion_03` | MOMENT FM 嵌入 PCA/投影維度 3 |
| 4 | `moment_motion_04` | MOMENT FM 嵌入 PCA/投影維度 4 |
| 5 | `moment_motion_05` | MOMENT FM 嵌入 PCA/投影維度 5 |
| 6 | `moment_motion_06` | MOMENT FM 嵌入 PCA/投影維度 6 |
| 7 | `moment_motion_07` | MOMENT FM 嵌入 PCA/投影維度 7 |
| 8 | `moment_motion_08` | MOMENT FM 嵌入 PCA/投影維度 8 |
| 9 | `moment_motion_09` | MOMENT FM 嵌入 PCA/投影維度 9 |
| 10 | `moment_motion_10` | MOMENT FM 嵌入 PCA/投影維度 10 |
| 11 | `moment_motion_11` | MOMENT FM 嵌入 PCA/投影維度 11 |

### Static（10 D）— 同 tab_v5（cx/cy/CSA/diameter 轉為 cm 後計算）

| # | Key | 說明 |
|---|-----|------|
| 0 | `csa_mean` | CSA 平均值 (**cm²**) |
| 1 | `csa_std` | CSA 標準差 |
| 2 | `csa_strain` | CSA 應變 |
| 3 | `swelling_ratio` | 腫脹率 |
| 4 | `eq_diam_mean` | 等效直徑平均 (**cm**) |
| 5 | `eq_diam_strain` | 等效直徑應變 |
| 6 | `circularity_mean` | 圓度平均 |
| 7 | `circularity_std` | 圓度標準差 |
| 8 | `aspect_ratio_mean` | 長寬比平均 |
| 9 | `aspect_ratio_std` | 長寬比標準差 |

### Texture（11 D）— 同 tab_v5 `cnn_features_00` ~ `cnn_features_10`

（同 tab_v5，紋理仍從**原始**影片讀取，未轉換 cm）

| # | Key | 說明 |
|---|-----|------|
| 0–10 | `cnn_features_00` ~ `cnn_features_10` | ConvNeXt-Tiny PCA/投影維度 0–10 |

### 與 tab_v5 的差異

`extract_video` 中先呼叫 `_scaled_samples_for_video` 將所有 FramePrediction 的幾何量（bbox, segmentation stats）透過 `resolve_depth_scale_for_video` 轉為 cm，再計算 motion 和 static 特徵。Texture 不受影響。

---

## tab_v6_lite

**檔案：** `v6.py` → `MotionStaticV6LiteFeatureExtractor`
**註冊名稱：** `tab_v6_lite`
**總維度：** 15 + 0 + 15 = **30 D**（同 tab_v5_lite）
**繼承自：** `MotionStaticV5LiteFeatureExtractor`
**⚠️ 物理單位：** **cm**

### Motion（15 D）— 同 tab_v5_lite `moment_motion_00` ~ `moment_motion_14`

| # | Key | 說明 |
|---|-----|------|
| 0 | `moment_motion_00` | MOMENT FM 嵌入 PCA/投影維度 0（cm 單位位移輸入） |
| 1 | `moment_motion_01` | MOMENT FM 嵌入 PCA/投影維度 1 |
| 2 | `moment_motion_02` | MOMENT FM 嵌入 PCA/投影維度 2 |
| 3 | `moment_motion_03` | MOMENT FM 嵌入 PCA/投影維度 3 |
| 4 | `moment_motion_04` | MOMENT FM 嵌入 PCA/投影維度 4 |
| 5 | `moment_motion_05` | MOMENT FM 嵌入 PCA/投影維度 5 |
| 6 | `moment_motion_06` | MOMENT FM 嵌入 PCA/投影維度 6 |
| 7 | `moment_motion_07` | MOMENT FM 嵌入 PCA/投影維度 7 |
| 8 | `moment_motion_08` | MOMENT FM 嵌入 PCA/投影維度 8 |
| 9 | `moment_motion_09` | MOMENT FM 嵌入 PCA/投影維度 9 |
| 10 | `moment_motion_10` | MOMENT FM 嵌入 PCA/投影維度 10 |
| 11 | `moment_motion_11` | MOMENT FM 嵌入 PCA/投影維度 11 |
| 12 | `moment_motion_12` | MOMENT FM 嵌入 PCA/投影維度 12 |
| 13 | `moment_motion_13` | MOMENT FM 嵌入 PCA/投影維度 13 |
| 14 | `moment_motion_14` | MOMENT FM 嵌入 PCA/投影維度 14 |

### Static — 無

### Texture（15 D）— 同 tab_v5_lite `cnn_features_00` ~ `cnn_features_14`

| # | Key | 說明 |
|---|-----|------|
| 0–14 | `cnn_features_00` ~ `cnn_features_14` | ConvNeXt-Tiny PCA/投影維度 0–14 |

---

## tab_v7 家族

**檔案：** `v7.py` → `_MotionStaticV7Base` 及子類別
**紋理骨幹：** ConvNeXt-Tiny
**運動骨幹：** MOMENT Foundation Model
**⚠️ 物理單位：** **cm**（depth scale 查表 + 自動估計）
**繼承自：** `MotionStaticV5FeatureExtractor`

### tab_v7（完整版）

**註冊名稱：** `tab_v7`, `tab_latest`
**類別：** `MotionStaticV7FeatureExtractor`
**總維度：** 8 + 8 + 8 = **24 D**
**公開順序：** Geometry → Texture → Motion

#### Geometry（8 D）— `TAB_V7_GEOMETRY_KEYS`

| # | Key | 說明 |
|---|-----|------|
| 0 | `csa_mean` | CSA 平均值 (**cm²**) |
| 1 | `csa_std` | CSA 標準差 |
| 2 | `eq_diam_mean` | 等效直徑平均 (**cm**) |
| 3 | `eq_diam_std` | 等效直徑標準差 |
| 4 | `circularity_mean` | 圓度平均 |
| 5 | `circularity_std` | 圓度標準差 |
| 6 | `aspect_ratio_mean` | 長寬比 (w/h) 平均 |
| 7 | `aspect_ratio_std` | 長寬比標準差 |

#### Texture（8 D）— `TAB_V7_TEXTURE_KEYS`

| # | Key | 說明 |
|---|-----|------|
| 0 | `cnn_features_00` | ConvNeXt-Tiny PCA/投影維度 0 |
| 1 | `cnn_features_01` | ConvNeXt-Tiny PCA/投影維度 1 |
| 2 | `cnn_features_02` | ConvNeXt-Tiny PCA/投影維度 2 |
| 3 | `cnn_features_03` | ConvNeXt-Tiny PCA/投影維度 3 |
| 4 | `cnn_features_04` | ConvNeXt-Tiny PCA/投影維度 4 |
| 5 | `cnn_features_05` | ConvNeXt-Tiny PCA/投影維度 5 |
| 6 | `cnn_features_06` | ConvNeXt-Tiny PCA/投影維度 6 |
| 7 | `cnn_features_07` | ConvNeXt-Tiny PCA/投影維度 7 |

#### Motion（8 D）— `TAB_V7_MOTION_KEYS`

| # | Key | 說明 |
|---|-----|------|
| 0 | `moment_motion_00` | MOMENT FM 嵌入 PCA/投影維度 0（cm 位移輸入 + displacement_scale） |
| 1 | `moment_motion_01` | MOMENT FM 嵌入 PCA/投影維度 1 |
| 2 | `moment_motion_02` | MOMENT FM 嵌入 PCA/投影維度 2 |
| 3 | `moment_motion_03` | MOMENT FM 嵌入 PCA/投影維度 3 |
| 4 | `moment_motion_04` | MOMENT FM 嵌入 PCA/投影維度 4 |
| 5 | `moment_motion_05` | MOMENT FM 嵌入 PCA/投影維度 5 |
| 6 | `moment_motion_06` | MOMENT FM 嵌入 PCA/投影維度 6 |
| 7 | `moment_motion_07` | MOMENT FM 嵌入 PCA/投影維度 7 |

#### MOMENT 運動流程（與 V5 相同但加入 displacement_scale）

1. 從原始 samples 提取 cx, cy → PCHIP 重采樣到 256 步
2. 計算 step-wise displacement (dx, dy)
3. **displacement_scale：** 乘以 `depth_scale.cm_per_px`（使 MOMENT 輸入為 cm 單位位移）
4. MOMENT FM embedding → pooling → PCA 到 8D

### tab_v7 子變體（消融實驗用）

| 註冊名稱 | 類別 | G (Geometry) | D (Deep Texture) | M (Motion) | 總維度 |
|----------|------|:---:|:---:|:---:|:---:|
| `tab_v7` / `tab_latest` | `MotionStaticV7FeatureExtractor` | ✅ 8D | ✅ 8D | ✅ 8D | **24 D** |
| `tab_v7_gd` | `MotionStaticV7GDFeatureExtractor` | ✅ 8D | ✅ 8D | ❌ | **16 D** |
| `tab_v7_gm` | `MotionStaticV7GMFeatureExtractor` | ✅ 8D | ❌ | ✅ 8D | **16 D** |
| `tab_v7_dm` | `MotionStaticV7DMFeatureExtractor` | ❌ | ✅ 8D | ✅ 8D | **16 D** |
| `tab_v7_g` | `MotionStaticV7GFeatureExtractor` | ✅ 8D | ❌ | ❌ | **8 D** |
| `tab_v7_d` | `MotionStaticV7DFeatureExtractor` | ❌ | ✅ 8D | ❌ | **8 D** |
| `tab_v7_m` | `MotionStaticV7MFeatureExtractor` | ❌ | ❌ | ✅ 8D | **8 D** |

**命名規則：** G = Geometry, D = Deep texture, M = Motion。子變體名稱標示**包含**的組件。

**子變體通道定義：** 每個子變體使用的通道定義與完整版 tab_v7 相同，只是根據 `INCLUDE_GEOMETRY`、`INCLUDE_TEXTURE`、`INCLUDE_MOTION` 布林值選擇性地包含/排除對應區塊。公開順序始終為 Geometry → Texture → Motion（跳過排除項）。

---

## tab_v8 家族

**檔案：** `v8.py` → `_MotionStaticV8Base` 及子類別
**註冊名稱：** `tab_v8`, `tab_v8_gdm`
**繼承自：** `_MotionStaticV7Base`
**紋理骨幹：** ConvNeXt-Tiny
**運動骨幹：** MOMENT Foundation Model
**⚠️ 物理單位：** **cm**

### tab_v8（完整版 GDM）

**總維度：** 2 + 8 + 8 = **18 D**
**公開順序：** Geometry → Texture → Motion

#### Geometry（2 D）— `TAB_V8_GEOMETRY_KEYS`

| # | Key | 說明 |
|---|-----|------|
| 0 | `csa_mean` | CSA 平均值 (**cm²**) — 採樣前 30% 置信幀平均 |
| 1 | `csa_std` | CSA 標準差 (**cm²**) — 採樣前 30% 置信幀標準差 |

#### Texture（8 D）— `TAB_V8_TEXTURE_KEYS`

| # | Key | 說明 |
|---|-----|------|
| 0–7 | `cnn_features_00` ~ `cnn_features_07` | ConvNeXt-Tiny PCA/投影維度 0–7 (採樣前 30% 置信幀權重平均) |

#### Motion（8 D）— `TAB_V8_MOTION_KEYS`

| # | Key | 說明 |
|---|-----|------|
| 0–3 | `moment_motion_mean_00` ~ `03` | MOMENT 投影到 4D 後，對時間維度取 mean |
| 4–7 | `moment_motion_std_00` ~ `03` | MOMENT 投影到 4D 後，對時間維度取 std |

### tab_v8 子變體（消融實驗用）

| 註冊名稱 | 類別 | G (2D) | D (8D) | M (8D) | 總維度 |
|----------|------|:---:|:---:|:---:|:---:|
| `tab_v8` | `MotionStaticV8FeatureExtractor` | ✅ | ✅ | ✅ | **18 D** |
| `tab_v8_gd` | `MotionStaticV8GDFeatureExtractor` | ✅ | ✅ | ❌ | **10 D** |
| `tab_v8_gm` | `MotionStaticV8GMFeatureExtractor` | ✅ | ❌ | ✅ | **10 D** |
| `tab_v8_dm` | `MotionStaticV8DMFeatureExtractor` | ❌ | ✅ | ✅ | **16 D** |
| `tab_v8_g` | `MotionStaticV8GFeatureExtractor` | ✅ | ❌ | ❌ | **2 D** |
| `tab_v8_d` | `MotionStaticV8DFeatureExtractor` | ❌ | ✅ | ❌ | **8 D** |
| `tab_v8_m` | `MotionStaticV8MFeatureExtractor` | ❌ | ❌ | ✅ | **8 D** |

---

## tsc_v5 家族

**檔案：** `v5_tsc.py` → `_TimeSeriesV5Base` 及子類別
**紋理骨幹：** ConvNeXt-Tiny
**⚠️ 物理單位：** **cm**（depth scale 查表 + 自動估計，同 tab_v7）
**繼承自：** `TimeSeriesV3ProFeatureExtractor`
**Sample Steps：** 64 / 128 / 256（預設 256）

### tsc_v5（完整版 GDM）

**註冊名稱：** `tsc_v5`, `tsc_latest`, `tsc_v5_64`, `tsc_v5_128`
**類別：** `TimeSeriesV5FeatureExtractor`
**總維度：** 6 通道 × n_steps = **384 D** (64) / **768 D** (128) / **1,536 D** (256)
**Flat key：** `tsv5_0000` ~ `tsv5_{n-1}`

#### 通道定義（6 通道）

| 通道 | 名稱 | 類別 | 說明 |
|:----:|------|:----:|------|
| 0 | `csa_t` | **G** (Geometry) | 橫截面積 CSA (**cm²**) — per-frame |
| 1 | `displacement_x` | **M** (Motion) | Step-wise x 幀間位移 (**cm**): `cx[t] − cx[t−1]` |
| 2 | `displacement_y` | **M** (Motion) | Step-wise y 幀間位移 (**cm**): `cy[t] − cy[t−1]` |
| 3 | `deep_tex_0` | **D** (Deep Texture) | ConvNeXt PCA/投影 通道 0 |
| 4 | `deep_tex_1` | **D** (Deep Texture) | ConvNeXt PCA/投影 通道 1 |
| 5 | `deep_tex_2` | **D** (Deep Texture) | ConvNeXt PCA/投影 通道 2 |

#### 與 tsc_v4 的差異

| 項目 | tsc_v4 | tsc_v5 |
|------|--------|--------|
| 總通道 | 15 | **6** |
| Static 通道 | 4 (csa, eq_diam, circularity, aspect_ratio) | **1** (csa) |
| Motion 通道 | 6 (speed, accel, disp_x/y median, heading_sin/cos) | **2** (step-wise dx/dy) |
| Deep Texture | 5 | **3** |
| Displacement 基準 | 中位數 (`cx − median(cx)`) | **Step-wise** (幀間差分) |
| Speed/Accel/Heading | ✅ | ❌（已移除） |
| Sample steps | 固定 256 | **可配置: 64 / 128 / 256** |
| 消融變體 | 無 | **7 種 (G/D/M/GD/GM/DM/GDM)** |

#### 信號處理流程

1. **Depth scale 轉換：** `resolve_depth_scale` → `scale_predictions_to_cm`（同 tab_v7 查表 + 自動估計）
2. **Pre-interpolation Hampel：** cx, cy, csa
3. **Interpolation：** PCHIP 插值到完整 timeline
4. **Post-interpolation S-G：** cx, cy, csa
5. **Step-wise Displacement 衍生：** `cx[t] − cx[t−1]`, `cy[t] − cy[t−1]`
6. **Texture：** ch 3–5 在 `finalize_batch` 由 ConvNeXt per-frame 嵌入 PCA 到 3D
7. **Resample：** 統一重采樣到目標 n_steps (64/128/256)

### tsc_v5 子變體（消融實驗用）

| 註冊名稱 | 類別 | G (1ch) | D (3ch) | M (2ch) | 總通道 |
|----------|------|:-------:|:-------:|:-------:|:------:|
| `tsc_v5` / `tsc_latest` | `TimeSeriesV5FeatureExtractor` | ✅ | ✅ | ✅ | **6** |
| `tsc_v5_gd` | `TimeSeriesV5GDFeatureExtractor` | ✅ | ✅ | ❌ | **4** |
| `tsc_v5_gm` | `TimeSeriesV5GMFeatureExtractor` | ✅ | ❌ | ✅ | **3** |
| `tsc_v5_dm` | `TimeSeriesV5DMFeatureExtractor` | ❌ | ✅ | ✅ | **5** |
| `tsc_v5_g` | `TimeSeriesV5GFeatureExtractor` | ✅ | ❌ | ❌ | **1** |
| `tsc_v5_d` | `TimeSeriesV5DFeatureExtractor` | ❌ | ✅ | ❌ | **3** |
| `tsc_v5_m` | `TimeSeriesV5MFeatureExtractor` | ❌ | ❌ | ✅ | **2** |

**命名規則：** G = Geometry, D = Deep Texture, M = Motion。子變體名稱標示**包含**的組件。

### Sample Step 變體

每個子變體均支援 3 種 sample step 數量，通過後綴指定：

| 後綴 | Steps | 範例 |
|------|:-----:|------|
| _(無後綴)_ | 256 | `tsc_v5`, `tsc_v5_gd` |
| `_64` | 64 | `tsc_v5_64`, `tsc_v5_gd_64` |
| `_128` | 128 | `tsc_v5_128`, `tsc_v5_gd_128` |

總計 7 變體 × 3 step = **21 個**註冊名稱（加上大寫別名共 40 個），另加 `tsc_latest` 指向 `tsc_v5`。

---

## 附錄：Z-Score 標準化規則

所有版本在 `finalize_batch` 階段對特徵進行 per-channel Z-score 標準化。

### Tabular 版本

| 版本 | 標準化對象 | 豁免規則 |
|------|-----------|----------|
| tab_v2 / tab_v2_extend | 全部 video_keys | ResNet PCA texture keys（key 含 `tex_pca`）→ mean=0, std=1 |
| tab_v3_lite | 全部 video_keys | 無（全部正常 Z-score） |
| tab_v3_pro | 全部 video_keys | 無 |
| tab_v4 | 全部 video_keys | 無 |
| tab_v5 ~ v7 | 全部 video_keys | motion（非 freeze 模式時 mean=0, std=1）; texture 區塊始終 mean=0, std=1 |

### TSC 版本

| 版本 | 標準化方式 | 豁免規則 |
|------|-----------|----------|
| tsc_v2 / tsc_v2_extend | per-channel Z-score（axis=0,2） | ch ≥ N_GEO_VARS (texture PCA) → mean=0, std=1 |
| tsc_v3_lite | per-channel Z-score | ch 9–11 (texture) → mean=0, std=1 |
| tsc_v3_pro / tsc_v4 | per-channel Z-score | deep texture channels → mean=0, std=1 |
| tsc_v5 | per-channel Z-score | deep texture channels (D) → mean=0, std=1 |

---

## 附錄：版本演化摘要

```
V2 ──── 手工運動 31D + CTS Static 35D + ResNet PCA
 │
 ├─ V2 Extend ── 手工運動 31D + CTS Static V2 59D + ResNet PCA
 │
V3 Lite ── 精簡手工運動 13D (無絕對位置) + Static 10D + GLCM 手工紋理 10D
 │
 ├─ V3 Pro ── 同 V3 Lite 但紋理改為 ConvNeXt (深度學習)
 │
V4 ──── 改良手工運動 15D (含曲線擬合) + Static 10D + ConvNeXt 11D
 │
V5 ──── MOMENT FM 運動 12D (取代手工) + Static 10D + ConvNeXt 11D
 │
 ├─ V5 Lite ── MOMENT FM 15D + 無 Static + ConvNeXt 15D
 │
V6 ──── 同 V5 但加入 cm 物理單位轉換
 │
 ├─ V6 Lite ── 同 V5 Lite + cm 轉換
 │
V7 ──── 精簡: Geometry 8D + ConvNeXt 8D + MOMENT 8D = 24D
         支援查表式 depth scale + 7 種消融子變體

── TSC 分支 ──

TSC V4 ── 15ch × 256: Static 4ch + Motion 6ch + ConvNeXt 5ch (cm)
 │
TSC V5 ── 6ch × 64/128/256: Geometry 1ch + Motion 2ch (step-wise disp) + ConvNeXt 3ch (cm)
          支援 7 種消融子變體 + 3 種 sample step
```

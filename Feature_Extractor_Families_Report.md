# Traking 專案：TAB 與 TSC 特徵提取器家族完整詳細報告

這是一份關於目前專案程式碼中所有 TAB (Tabular / 表格型) 與 TSC (Time-Series Classification / 時間序列型) 特徵提取器的極其詳細、無遺漏的報告。特徵提取器家族從最初的 v3 系列演進至最新的 vX/TabX 版本，在深度學習引入、特徵降維、信心度過濾 (Confidence Filtering) 與深度尺度校準 (Depth Calibration) 上進行了多次的優化。

---

## 1. TAB (Tabular / 表格型) 特徵提取器家族

此類別的提取器會將整段影片 (或是篩選出的多個影格) 的資訊聚合成一組 **固定維度的一維向量**，適用於 XGBoost、RandomForest 或 LightGBM 等傳統機器學習與表格型模型。

### 1.1 `tab_v3_lite` (非深度學習 / 基礎手作特徵)
- **總維度**: 33D (每支影片)
- **類型說明**: 不包含任何深度學習模型。紋理使用傳統的影像處理 (GLCM)，運動特徵使用數學統計。
- **通道詳細清單 (Channel Breakdown)**:
  - **運動特徵 (13D)**:
    - 點數量 `num_points`, 總影格時長 `duration_frames`, 軌跡長度 `path_length`
    - 直線度比率 `straightness_ratio`
    - 速度統計 `mean_speed`, `std_speed`, `median_speed`
    - 加速度統計 `mean_acc`, `std_acc`
    - 針對中位數的位移量 `disp_median_mean`, `disp_median_std`, `disp_median_max`
    - 平均航向改變量 `mean_heading_change`
  - **靜態/幾何特徵 (10D)**:
    - CSA (橫截面積) `csa_mean`, `csa_std`, 相對應變率 `csa_strain_rate`
    - 腫脹比 `swelling_ratio` (max_CSA / min_CSA)
    - 等效直徑 `eq_diam_mean`, 等效直徑應變率 `eq_diam_strain_rate`
    - 圓度 `circularity_mean`, `circularity_std`
    - 邊界框長寬比 `aspect_ratio_mean`, `aspect_ratio_std`
  - **紋理特徵 (10D / 傳統 GLCM)**:
    - 灰階共生矩陣(GLCM) 對比度 `tex_glcm_contrast_mean`, `tex_glcm_contrast_std`
    - GLCM 同質性 `tex_glcm_homogeneity_mean`, `tex_glcm_homogeneity_std`
    - GLCM 能量 `tex_glcm_energy_mean`, GLCM 相關性 `tex_glcm_correlation_mean`
    - 平均灰階值 `tex_gray_mean`, 灰階值標準差 `tex_gray_std`
    - 梯度 `tex_grad_mean`, `tex_grad_std`

### 1.2 `tab_v3_pro` (引入深度紋理)
- **總維度**: 33D (每支影片)
- **類型說明**: 將 v3-Lite 的 GLCM 傳統紋理替換為神經網路 (ConvNeXt-Tiny) 提取的深度特徵。
- **通道詳細清單**:
  - **運動特徵 (13D)**: 與 v3-Lite 相同。
  - **靜態/幾何特徵 (10D)**: 與 v3-Lite 相同。
  - **紋理特徵 (10D / 深度學習)**:
    - 使用 ConvNeXt 的特徵。預設擷取 5 幀影像 (96x96)，並支援 `mean` 平均池化或以物件檢測信心度 `score_weighted` 進行加權池化。

### 1.3 `tab_v4` (擴展運動特徵)
- **總維度**: 36D (每支影片)
- **類型說明**: 加強了運動特徵的捕捉，加入了軌跡曲率與多項式擬合。
- **通道詳細清單**:
  - **運動特徵 (15D)**:
    - 增加了運動效率 (淨位移 / 總軌跡長)。
    - 加強了對軌跡形狀的測量：包含了曲線振幅 `curve_amplitude`、曲率 `curve_curvature`、以及二階多項式擬合優度 `curve_fit_r2`。
    - 其餘保留了時間、路徑長、速度、加速度的平均值與標準差。
  - **靜態/幾何特徵 (10D)**: 與 v3 相同。
  - **紋理特徵 (11D / 深度學習)**: ConvNeXt 特徵 (10 維 + 1 維填充/調整)。

### 1.4 `tab_v5` & `tab_v5_lite` (引入 MOMENT 時間序列基礎模型)
- **總維度**: 33D (標準版), 30D (Lite 版)
- **類型說明**: 使用 MOMENT-1-base (大規模時間序列預訓練模型) 來提取軌跡特徵。
- **通道詳細清單**:
  - **運動特徵 (12D / MOMENT)**: 從 `MOMENTPipeline` 抽取的 12 維時序嵌入向量。軌跡預先使用 PCHIP 插值法重採樣至 256 步以適應模型。 (Lite 版為 15D 手作特徵)。
  - **靜態/幾何特徵 (10D)**: 與 v4 相同。
  - **紋理特徵 (11D / 深度學習)**: ConvNeXt 提取的 8D 基礎特徵 + 3D 變體。

### 1.5 `tab_v7` (引入深度/像素校準、極簡化)
- **別名/註冊名**: `tab_v7`, `tab_v7_gd`, `tab_v7_gm`, `tab_v7_dm`, `tab_v7_g`, `tab_v7_d`, `tab_v7_m`, `tab_latest`
- **總維度**: 24D (完整 GDM 組合)
- **類型說明**: 納入了 **Depth Calibration** (將像素轉換為真實世界 cm)，以便跨器材/跨距離基準的標準化。
- **通道詳細清單 (8G + 8M + 8D)**:
  - **幾何 G (8D)**: `csa`, `eq_diam`, `circularity`, `aspect_ratio` 這四個特性的 `mean` 與 `std`。
  - **運動 M (8D / MOMENT PCA)**: MOMENT 嵌入經 PCA 降維至 4 維，並整合為一組 8 維向量 (`moment_motion_00` ~ `07`)。
  - **深度紋理 D (8D / CNN)**: 神經網路特徵 `cnn_features_00` ~ `07`。
- *註:* `_gd` 代表只有 Geometry + Deep (16D) 等不同的消融變數 (Ablation Variants)。

### 1.6 `tab_v8` (極簡幾何、高信心度過濾 + 軟機率)
- **總維度**: 20D (每支影片)
- **類型說明**: 移除了高雜訊的邊界框特徵，並**強力引入 Top 30% 信心度過濾機制 (Confidence Filtering)** 以確保只取用品質最好的偵測結果。
- **通道詳細清單**:
  - **幾何特徵 (2D)**: 嚴格只保留 `csa_mean` 以及 `csa_std`，並以 Top 30% 高信心度偵測框取無加權平均。
  - **運動特徵 (8D / MOMENT PCA)**: 4D PCA 的均值 (4D) `moment_motion_mean_00~03` + 標準差 (4D) `moment_motion_std_00~03`。
  - **紋理特徵 (9D / CNN + Evidence)**:
    - 信心度加權平均的特徵 `cnn_features_00~07` (8D)。
    - **軟機率 (1D)**: `cnn_disease_soft_ratio` (由紋理網路的預訓練分類頭直接輸出的患病軟機率，作為直接證據)。

### 1.7 `tab_v9` (v8 的衍生，恢復部分幾何)
- **總維度**: 22D (每支影片)
- **類型說明**: 在類似 v8 的 Top 30% 過濾條件下，稍微補回了幾何形狀資訊。
- **通道詳細清單**:
  - **幾何特徵 (6D)**: 除了 CSA，額外加回 `circularity_mean`, `circularity_std`, `aspect_ratio_mean`, `aspect_ratio_std`。
  - **運動特徵 (8D)**: 同 v8 (MOMENT PCA)。
  - **紋理特徵 (8D)**: 同 v8，但是移除了單獨的 soft probability，直接給出 8D 深層特徵。

### 1.8 `TabX` (手作強健軌跡統計、高壓縮)
- **別名/註冊名**: `tabx`, `tab_x`, `tabX` (以及變體 `_gd`, `_gm`, `_dm`, `_g`, `_d`, `_m`)
- **總維度**: 15D (完整 GDM 組合)
- **類型說明**: **拋棄了龐大的 MOMENT 嵌入**，轉而挑選在 LOSO (Leave-One-Subject-Out) 實驗中抗雜訊且最具信號價值的 5 項精簡手作運動特徵。
- **通道詳細清單**:
  - **幾何特徵 (2D)**: `csa_mean`, `csa_std` (高信心度過濾)。
  - **運動特徵 (5D / Compact)**:
    1. `displacement_y_std`: 垂直步階變異性 (y 軸差異的標準差)。
    2. `net_displacement`: 首尾端點直線淨位移。
    3. `motion_efficiency`: 運動效率 (淨位移 / 總軌跡長)。
    4. `range_y`: 垂直軌跡寬度 (最大 y - 最小 y)。
    5. `pca_minor_ratio`: 軌跡協方差特徵值短軸/長軸比 (反映運動軌跡的扁長程度)。
  - **紋理特徵 (8D / CNN + Evidence)**: 5D 取自 `cnn_features_00~04` + 1D `cnn_disease_soft_ratio` (剩餘的維度做了調整或補齊)。

---

## 2. TSC (Time-Series Classification / 時間序列) 特徵提取器家族

此類別不會將影片壓扁成單一向量，而是為**每個時間步 (Time Step)** 產生一組特徵。最終輸出的維度格式為 `(Channels × TimeSteps)`，適用於 1D-CNN、RNN、Transformer、PatchTST、MultiRocket 等時序模型。

### 2.1 `tsc_v3_lite`
- **參數設定**: 12 通道 × 預設 256 步 = 3,072D
- **類型說明**: 全非深度特徵框架，從開頭至結尾均勻重採樣至 256 步。
- **逐影格 (Per-frame) 通道**:
  - 0: `ts_speed` (像素速度)
  - 1: `ts_accel` (加速度)
  - 2, 3: `ts_dx_median`, `ts_dy_median` (距中位數的 x,y 位移)
  - 4, 5: `ts_heading_sin`, `ts_heading_cos` (航向角的正弦與餘弦)
  - 6: `ts_csa_norm` (CSA 面積)
  - 7: `ts_eq_diam_norm` (等效直徑)
  - 8: `ts_aspect_ratio` (長寬比)
  - 9~11: `ts_glcm_contrast`, `ts_glcm_homogeneity`, `ts_gray_mean` (傳統影像紋理特徵)

### 2.2 `tsc_v3_pro`
- **參數設定**: 12 通道 × 預設 256 步 = 3,072D
- **類型說明**: 架構同 v3-Lite，但將通道 9~11 替換為 CNN (ConvNeXt-Tiny) 主幹網路與投影頭提取出來的 3D 深層特徵。

### 2.3 `tsc_v4`
- **參數設定**: 15 通道 × 預設 256 步 = 3,840D
- **類型說明**: 加入深度尺度 (cm 單位)。
- **逐影格通道**:
  - 0~3 (靜態): `ts_csa` (cm²), `ts_eq_diam`, `ts_circularity`, `ts_aspect_ratio`。
  - 4~9 (運動計算變更為 cm 基準): `ts_speed`, `ts_accel`, `ts_disp_x`, `ts_disp_y`, `ts_heading_sin`, `ts_heading_cos`。
  - 10~14 (深度紋理): 5D CNN 特徵 (`ts_deep_*`)，使用 `finalize_batch()` 中的 PCA 動態降維填入。

### 2.4 `tsc_v5` (包含各種長度變體 `_32`, `_64`, `_128`, `_512` 以及 G/D/M 組合)
- **參數設定**: 8 通道 × 預設 256 步 = 2,048D (預設)
- **類型說明**: 高度最佳化且高度可自定義通道的 TSC 方案。(有 alias 為 `tsc_latest`)。
- **逐影格通道**:
  - 0: `csa_t` (幾何: 即時真實面積 cm²)。
  - 1: `disp_x` (上一步至這一步的 x 位移 cm)。
  - 2: `disp_y` (上一步至這一步的 y 位移 cm)。
  - 3: `cum_disp_x` (從第 0 影格開始的 x 軸累積位移 cm)。
  - 4: `cum_disp_y` (從第 0 影格開始的 y 軸累積位移 cm)。
  - 5~7: `deep_tex_*` (3D 降維後的 CNN 紋理特徵)。

### 2.5 `tsc_vx` (極簡化時序特徵，高壓縮率)
- **參數設定**: 4 通道 × 預設 256 步 = 1,024D
- **類型說明**: 最輕量化的組合。去除了向量座標，僅保留基礎維度以降低模型的過擬合 (Overfitting) 機率。
- **逐影格通道**:
  - 0: `csa_t` (即時對應面積 cm²)。
  - 1: `displacement_t` (步階歐幾里得直線距離 √(dx²+dy²) cm)。
  - 2: `cum_ratio` (累積距離比例，數值從起點 0 正規化至終點的 1)。
  - 3: `soft_prob_t` (直接來自分類頭的深層軟機率: 該影格的 P(disease))。

---

## 3. EXT (Extended / 特別專案延伸型) 特徵提取器家族

此類別為針對特定研究或特殊架構 (如 MultiRocket 或 CTS 特有管線) 所保留或特化的提取器。

### 3.1 `motion_texture_static` (針對表格型)
- **總維度**: 132D (每支影片)
- **類型說明**: 針對 CTS (腕隧道症候群或其他特有醫學量測) 做高度特化的龐大特徵組。
- **通道詳細清單**:
  - 運動 (31D): 基於 `MOTION_FEATURE_KEYS`。
  - CTS 靜態特徵 (35D): 包含了更細節的超音波迴聲強度 (echo intensity)、神經位移量 (nerve displacement)、展平指數 (flattening) 等非常特定於醫學影像的測量。
  - 深層特徵 (66D): 來自於截斷在 Layer 3 的 ResNet-18 (ImageNet 預訓練) 的 PCA 降維資料，並結合 Segmentation Mask (遮罩) 僅對 ROI (感興趣區域) 提取紋理。

### 3.2 `time_series` (針對時序型)
- **總維度**: 18 通道 × 128 步 = 2,304D
- **類型說明**: 固定取 128 步長，且配合 ResNet-18 特徵與 MultiRocket, TimeMachine 分類器的一種穩定基準選擇。
- **逐影格通道**:
  - 0~9 (幾何/運動學 10D): 質心 `ts_cx`, `ts_cy`；邊界框 `ts_bw`, `ts_bh`, `ts_area`；遮罩真實面積 `ts_seg_area`；`ts_circularity`；`ts_eq_diam`；`ts_speed`；`ts_flat` (展平)。
  - 10~17 (紋理 8D): 將 ResNet-18 對 ROI 取樣經 PCA 後輸出的 `ts_tex_pca_0~7` 特徵。

---

## 總結核心設計模式 (Key Design Patterns)

1. **信心度過濾 (v8, v9, TabX)**
   摒棄了「所有影格都要納入計算」的舊思維。現在會過濾並挑選 **Top 30%** 高物件追蹤/檢測信心度的影格。靜態面積採用平均，深層特徵採用信心度加權平均 (`confidence-weighted mean`)。
   
2. **像素與真實物理單位的轉換 (Depth Calibration, 自 v7 起)**
   使用超音波畫面上的量測標尺(Ruler)預估 `depth-scale`，將模型輸入徹底從 `pixels (像素)` 單位解放成 `cm (公分)` 單位，增強各種機器來源資料的強健度。

3. **Motion (運動特徵) 大翻新**
   - **傳統**: 速度、加速度極值。
   - **大模型基礎 (v5, v7-v9)**: 送進時間序列神經網路 MOMENT 抽取高維特徵然後利用 PCA 降維。
   - **實用特化 (TabX, vX)**: 捨棄 MOMENT，改用高效率的 y 軸步長變異數 (`displacement_y_std`) 及運動效率 (`motion_efficiency`)，大幅降低維度以避免高維度帶來的雜訊。

4. **直接引入「軟機率 (Soft Evidence)」做為特徵**
   自 v8 / TabX / tsc_vx 以降，除了傳統的 Embeddings 外，直接將影像特徵分類頭輸出出的 **P(disease) (疾病機率)** 設為一個單獨的 Channel `cnn_disease_soft_ratio`。這個 Channel 極大程度強化了下游分類器的表現。
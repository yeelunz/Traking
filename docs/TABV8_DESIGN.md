# TabV8 特徵提取器設計文檔

## 設計時間
2026-04-28

## 總結
TabV8 是基於 TabV7 的進化版本，核心改進是引入**信心度加權的幾何特徵計算**，專注於高品質檢測幀而非全影片統計。

---

## 1. 核心變更

### 1.1 移除的特徵字段（4 fields）
從 TAB_V7_GEOMETRY_KEYS 中移除：
- ~~`aspect_ratio_mean`~~
- ~~`aspect_ratio_std`~~
- ~~`circularity_mean`~~
- ~~`circularity_std`~~

**原因**：
- 這四個字段在實踐中的判別能力有限
- 移除後維度更緊湊（24D → 20D）
- 可讓模型專注於更核心的特徵

### 1.2 計算邏輯變更（關鍵改進）

#### V7（全影片統計）：
```
1. usable_samples = [s for s in samples if has_segmentation(s)]
2. for each metric (CSA, eq_diam):
   - compute mean/std on ALL usable_samples
```

#### V8（信心度前30% 幀）：
```
1. usable_samples = [s for s in samples if has_segmentation(s)]
2. Extract confidence from usable_samples (fallback to 1.0 if missing)
3. Find 30% confidence threshold
   - top_k = max(1, ceil(len(usable_samples) * 0.30))
   - threshold = sorted(confidences)[n - top_k]
4. high_confidence_samples = [s for s in usable_samples if s.confidence >= threshold]
5. for each metric (CSA, eq_diam):
   - compute mean/std on high_confidence_samples ONLY
```

**直觀解釋**：
- 假設有 10 幀，confidence 值為 [0.95, 0.92, 0.88, 0.85, 0.80, ...]
- 30% 的頂部 = ceil(10 × 0.30) = 3 幀
- 只對這 3 幀（最高信心度）計算幾何統計
- 這樣過濾掉低品質檢測，提高特徵信號品質

---

## 2. 新的特徵結構

### 2.1 特徵維度

```python
TAB_V8_GEOMETRY_KEYS = [
    "csa_mean",
    "csa_std",
    "eq_diam_mean",
    "eq_diam_std",
]  # 4D

TAB_V8_TEXTURE_KEYS = [f"cnn_features_{i:02d}" for i in range(8)]  # 8D
TAB_V8_MOTION_KEYS = [f"moment_motion_{i:02d}" for i in range(8)]   # 8D

TAB_V8_TOTAL_DIM = 4 + 8 + 8 = 20D
```

### 2.2 特徵順序
影片層級輸出順序：`GEOMETRY → TEXTURE → MOTION`

```
[csa_mean, csa_std, eq_diam_mean, eq_diam_std,     # Geometry (4D)
 cnn_features_00, ..., cnn_features_07,            # Texture (8D)
 moment_motion_00, ..., moment_motion_07]          # Motion (8D)
```

---

## 3. 邊界情況處理

### 3.1 Confidence 為 None 時
```python
if sample.confidence is None:
    effective_confidence = 1.0  # 視為完全信心度
```

**原因**：
- 避免過度過濾
- 若信息缺失，保留該樣本
- 符合「樂觀」原則

### 3.2 Usable Samples 過少
```python
usable_count = len(usable_samples)
top_k = max(1, np.ceil(usable_count * 0.30))
```

**例子**：
- 1 frame: top_k = max(1, ceil(0.3)) = 1 ✓
- 2 frames: top_k = max(1, ceil(0.6)) = 1 ✓
- 3 frames: top_k = max(1, ceil(0.9)) = 1 ✓
- 4 frames: top_k = max(1, ceil(1.2)) = 2 ✓
- 10 frames: top_k = max(1, ceil(3.0)) = 3 ✓

### 3.3 所有 Usable Samples 的 Confidence 相同
```python
# 排序後全部相等，閾值設定為最小值
# 結果：所有樣本都被包含，等同全影片計算
# 這是可接受的降級行為
```

### 3.4 沒有任何 Usable Samples
```python
# 返回零向量，與 V7 行為相同
return {
    "csa_mean": 0.0,
    "csa_std": 0.0,
    "eq_diam_mean": 0.0,
    "eq_diam_std": 0.0,
}
```

---

## 4. 實現細節

### 4.1 幾何特徵計算函數

```python
def _compute_geometry_tab_v8(
    samples: Sequence[FramePrediction],
    confidence_percentile: float = 0.30,
) -> Dict[str, float]:
    """
    計算幾何特徵，只對高信心度幀進行統計。
    
    Args:
        samples: 原始幀預測列表
        confidence_percentile: 要保留的頂部百分比（預設 30%）
    
    Return:
        4D 幾何特徵向量 (csa_mean, csa_std, eq_diam_mean, eq_diam_std)
    """
    # Step 1: 過濾有 segmentation stats 的樣本
    usable = [
        s for s in samples
        if s.segmentation and s.segmentation.stats 
        and getattr(s.segmentation.stats, "area_px", 0.0) > 0
    ]
    
    if not usable:
        return {k: 0.0 for k in TAB_V8_GEOMETRY_KEYS}
    
    # Step 2: 提取信心度
    confidences = np.array([
        float(s.confidence) if s.confidence is not None else 1.0
        for s in usable
    ], dtype=np.float64)
    
    # Step 3: 計算 30% 閾值
    top_k = max(1, int(np.ceil(len(usable) * confidence_percentile)))
    sorted_confidences = np.sort(confidences)[::-1]  # 降序
    threshold = float(sorted_confidences[top_k - 1])
    
    # Step 4: 過濾高信心度樣本
    high_conf_samples = [
        s for s in usable
        if (s.confidence is None or s.confidence >= threshold)
    ]
    
    if not high_conf_samples:
        high_conf_samples = usable[:top_k]
    
    # Step 5: 計算統計量
    feat = OrderedDict()
    
    areas = np.array(
        [s.segmentation.stats.area_px for s in high_conf_samples],
        dtype=np.float64
    )
    eq_diams = np.array(
        [s.segmentation.stats.equivalent_diameter_px for s in high_conf_samples],
        dtype=np.float64
    )
    
    if areas.size:
        feat["csa_mean"] = float(areas.mean())
        feat["csa_std"] = _safe_std_v4(areas)
    else:
        feat["csa_mean"] = 0.0
        feat["csa_std"] = 0.0
    
    if eq_diams.size:
        feat["eq_diam_mean"] = float(eq_diams.mean())
        feat["eq_diam_std"] = _safe_std_v4(eq_diams)
    else:
        feat["eq_diam_mean"] = 0.0
        feat["eq_diam_std"] = 0.0
    
    # 清理 NaN/Inf
    for key in TAB_V8_GEOMETRY_KEYS:
        value = float(feat.get(key, 0.0))
        feat[key] = value if np.isfinite(value) else 0.0
    
    return feat
```

### 4.2 類結構

```python
class _MotionStaticV8Base(MotionStaticV5FeatureExtractor):
    """
    TabV8 基類：
    - 簡化的幾何特徵 (4D)
    - 信心度加權計算
    - 其他部分與 V7 相同
    """
    INCLUDE_GEOMETRY: bool = True
    INCLUDE_TEXTURE: bool = True
    INCLUDE_MOTION: bool = True
    
    CONFIDENCE_PERCENTILE: float = 0.30  # 可配置
```

---

## 5. 變群組（Variants）

與 V7 相同，支持以下變群組：

| 名稱 | Geometry | Texture | Motion | 維度 |
| --- | :---: | :---: | :---: | ---: |
| `tab_v8` | ✓ | ✓ | ✓ | 20D |
| `tab_v8_GD` | ✓ | ✓ | ✗ | 12D |
| `tab_v8_GM` | ✓ | ✗ | ✓ | 12D |
| `tab_v8_DM` | ✗ | ✓ | ✓ | 16D |
| `tab_v8_G` | ✓ | ✗ | ✗ | 4D |
| `tab_v8_D` | ✗ | ✓ | ✗ | 8D |
| `tab_v8_M` | ✗ | ✗ | ✓ | 8D |

---

## 6. 與 V7 的性能影響預期

### 6.1 預期改進
- **特徵信號更清晰**：移除 aspect_ratio/circularity 後從低品質幀的噪聲中清潔
- **更穩定的統計量**：只在高信心度上計算，減少異常值影響
- **模型解釋性更好**：4D 更簡潔，專注於面積與直徑兩個核心量度

### 6.2 可能的風險
- **資訊損失**：移除的 4 個字段確實含有某些信息
  - 緩解方案：Motion 和 Texture 會補償
  - 驗證方案：需要實驗對比
- **Confidence 依賴**：如果 confidence 計算有偏，會影響特徵品質
  - 緩解方案：Confidence None 時 fallback 到 1.0
  - 驗證方案：需要檢查 confidence 值的分佈

### 6.3 驗證計畫
```
實驗項目：
1. 對比 V7 vs V8 在相同數據集上的 AUC/ACC
2. 檢查 confidence 值的分佈（確認 30% 過濾是否合理）
3. 分析特徵重要性（看移除的字段是否真的不重要）
4. 性能 benchmark（確認沒有顯著變慢）
```

---

## 7. 文檔更新計畫

### 7.1 需更新文件
1. `tracking/classification/feature_extractors/v8.py` - 新增
2. `tests/test_feature_extractors_v8.py` - 新增
3. `analysis/feature_extractor_guide.md` - 新增 v8 小節
4. `docs/feature_extraction_report.md` - 更新表格

### 7.2 更新內容
- 表格中新增 TabV8 行
- 特徵尺寸對比表
- 推薦使用場景
- 與 V7 的差異說明

---

## 8. 版本控制

### 提交信息範本
```
feat(feature_extractors): introduce tab_v8

- Remove aspect_ratio and circularity fields (4D → 4D geometry)
- Introduce confidence-weighted geometry computation (top 30%)
- Total dimension reduced: 24D → 20D
- Add comprehensive unit tests and documentation
- Backward compatible with existing V7 infrastructure
```

---

## 9. 簽核清單

### 設計驗證
- [x] 移除字段的決策已核實（無其他依賴）
- [x] 30% 百分位數的計算邏輯已驗證
- [x] 邊界情況已列舉並處理
- [x] Confidence None 的 fallback 已定義
- [ ] 與現有專案的兼容性已評估（TODO in code review）

### 實現檢查
- [ ] V8 特徵提取器已完整實現
- [ ] 單元測試覆蓋全部邊界情況
- [ ] 與 V7 測試並行執行，確保無迴歸
- [ ] 文檔已全部更新

### 性能驗證
- [ ] 新代碼無性能下降
- [ ] Confidence 篩選邏輯效率可接受
- [ ] 記憶體使用未增加

---

## 附錄：快速參考

### 記憶體佔用對比
```
V7 Geometry:  8 fields × 4 bytes = 32 bytes
V8 Geometry:  4 fields × 4 bytes = 16 bytes
             Saved: 16 bytes per video feature vector
```

### 邏輯對比程式
```python
# V7
areas_stats = np.array([s.area for s in all_usable])
v7_csa_mean = areas_stats.mean()

# V8
high_conf = filter_top_30_percent_by_confidence(all_usable)
areas_stats = np.array([s.area for s in high_conf])
v8_csa_mean = areas_stats.mean()
# Result: v8_csa_mean may be higher/lower depending on quality distribution
```


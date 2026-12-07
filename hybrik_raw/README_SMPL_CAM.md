# CoachMe 資料集：花式滑冰的 HybrIK 原始輸出（SMPL 參數與相機參數）

這份是 CoachMe 資料集的補充檔（草稿，尚未發布）。釋出版花式滑冰骨架（每影格 22 個 SMPL 關節、66 個數字）是從 HybrIK 的輸出取出來的。這裡放同一次 HybrIK 輸出裡的 SMPL 參數與相機參數，讓使用者可以自己還原姿態、重新投影到影像上，或換用別的 SMPL 工具。

這次只釋出花式滑冰。兩個拳擊部分沒有附參數，見「拳擊部分」一節。

## 覆蓋範圍（花式滑冰）

| 內容 | 數量 | 與釋出骨架的差異 |
|---|---|---|
| train 與 test 片段 | 351 個片段，來自 217 支影片 | 逐位元相同（最大差 0.0） |
| 標準動作（Single_Axel、Double_Axel、Loop、Lutz） | 4 | 逐位元相同 |

## 檔案

```
README_SMPL_CAM.md
figure_skating/
  hybrik_raw_train_1.npz    train 影片的前一半（約 32 MB）
  hybrik_raw_train_2.npz    train 影片的後一半（約 24 MB）
  hybrik_raw_test.npz       test 影片（約 13 MB）
  standard_hybrik_raw.npz   4 個標準動作（約 0.6 MB）
  index.json                片段到來源影片、檔案與影格範圍的對照，以及驗證誤差
```

train 分成兩個檔只是為了讓每個檔都小於 50 MB，沒有其他意義。影片按編號排序後對半分，同一支影片的所有片段在同一個檔裡。

`.npz` 裡的鍵是 `<來源鍵>__<欄位>`，例如 `468401272673533989__betas`。來源鍵在片段檔裡是影片編號，在標準動作檔裡是標準動作名稱（`Lutz` 等）。同一支影片切出多個片段時，這些片段共用同一份參數，所以參數是按影片存的（217 份），不是按片段存的（351 份）。

`index.json` 的 `clips` 依釋出檔的順序（先 train 再 test）每個片段一筆，`standards` 列 4 個標準動作。欄位：

- `clip`：釋出檔裡的 `video_name`
- `split`：`train`、`test`，標準動作是 `standard`
- `source_key`：在 npz 裡的來源鍵
- `file`：這個來源鍵存在哪個 npz 檔
- `frame_start`、`frame_end`：這個片段對應來源影格的範圍，起點含、終點不含。所有片段都是整支來源（0 到 T），釋出的骨架沒有再切過
- `num_frames`：T
- `max_err_stored_joints`、`mean_err_stored_joints`：釋出骨架與來源 `joints24` 前 22 個關節的最大與平均絕對差
- `max_err_smpl_recompute`、`mean_err_smpl_recompute`：釋出骨架與「用 SMPL 從旋轉矩陣和 betas 重算」的最大與平均絕對差
- `has_params`：這個片段有沒有參數（花式滑冰全部是 true）

## 欄位

每個欄位的第一維都是影格數 T，與釋出骨架的 T 相同。全部是 float32，`image_hw` 是 int32。

| 欄位 | 形狀 | 意思 |
|---|---|---|
| `pose_rotmat` | (T, 24, 3, 3) | SMPL 24 個關節的旋轉矩陣。第 0 個是骨盆（全域朝向，相對相機），其餘是相對父關節的旋轉。HybrIK 輸出的 `pred_thetas` |
| `pose_axis_angle` | (T, 24, 3) | 同一組旋轉轉成旋轉向量（軸角），方便餵給一般的 SMPL 程式。這是從 `pose_rotmat` 算出來的，不是 HybrIK 直接存的 |
| `betas` | (T, 10) | SMPL 體型參數（中性體型），每影格各估一次，沒有跨影格平均 |
| `phi` | (T, 23, 2) | HybrIK 預測的各關節扭轉角（cos、sin），逆運動學用，一般用不到 |
| `joints24` | (T, 24, 3) | HybrIK 輸出的 SMPL 24 關節（`pred_xyz_24_struct`）。釋出骨架就是它的前 22 個。骨盆在原點 |
| `joints29` | (T, 29, 3) | 神經網路預測的 29 個關節（24 個 SMPL 加 5 個末端），骨盆在原點，單位同 `joints24` |
| `uvd29` | (T, 29, 3) | 29 個關節在裁切框裡的 2D 位置加深度（網路的直接輸出）。u、v 是以裁切框寬度為單位、框中心為原點的座標，d 是深度 |
| `scores29` | (T, 29) | 29 個關節的信心分數 |
| `cam_scale` | (T,) | HybrIK 預測的相機縮放（弱透視尺度），輸出檔裡的 `pred_camera` |
| `transl` | (T, 3) | 骨盆在相機座標系的位置，單位公尺 |
| `cam_root` | (T, 3) | 輸出檔裡的 `pred_cam_root`。在所有花式滑冰檔案裡與 `transl` 完全相同 |
| `transl_camsys` | (T, 3) | `transl × 256 ÷ bbox 寬度`，HybrIK 示範程式附帶存的，換算到裁切框座標系，一般用不到 |
| `bbox_xyxy` | (T, 4) | HybrIK 實際拿去推論的裁切框，影像像素座標 `[x1, y1, x2, y2]`。這是偵測框依 HybrIK 的長寬比與放大倍率擴大後的方框（寬高相等），不是偵測器直接給的框 |
| `image_hw` | (T, 2) | 影像高與寬（像素） |

沒有存進來的：HybrIK 的 `pred_xyz_17`（17 關節）、`img_path`（來源機器上的影格路徑）。

## 座標系與單位

- 座標系是 HybrIK 的相機座標系：x 朝影像右、y 朝下、z 朝前（遠離相機）。
- `joints24`、`joints29` 的單位是「公尺除以 2.2」（HybrIK 的深度因子 2.2）。釋出骨架沿用這個尺度，所以頭到腳約 0.6，不是公尺。要換回公尺，乘以 2.2。
- `transl`、`cam_root` 的單位是公尺。
- 骨盆在相機座標系的絕對位置是 `joints24 × 2.2 + transl`（`transl` 要加在每個關節上）。釋出骨架把骨盆放在原點，所以沒有這項全域位置。

## 相機模型

HybrIK 用固定的針孔相機。把上面算出的相機座標系公尺座標 `(X, Y, Z)` 投影到原始影像：

```
f   = 1000 / 256 × (bbox_xyxy[2] - bbox_xyxy[0])    # 焦距，單位像素，每影格隨裁切框寬度變
u   = f × X / Z + 影像寬 / 2
v   = f × Y / Z + 影像高 / 2
```

主點是影像中心。這是 HybrIK 示範程式畫網格時用的相機（焦距 1000 對應 256 像素的裁切框），不是實際相機的校正結果，手機的真實焦距與鏡頭畸變都沒有考慮。

我們用 `uvd29` 檢查這個投影：217 支影片的 24 個關節，投影位置與網路直接輸出的 2D 位置，逐影片取中位數的差，中位數是 1.6 像素（第 95 百分位 3.3 像素）。這個差來自 `joints24` 是逆運動學解出的、`uvd29` 是網路直接預測的，兩者本來就不完全一致。

## 從參數還原釋出的 22 關節骨架

最簡單的做法，直接取存好的關節：

```python
import json, numpy as np
index = json.load(open('figure_skating/index.json'))
clip = next(c for c in index['clips'] if c['clip'] == '468401272673533989_0')
raw = np.load('figure_skating/' + clip['file'])
key = clip['source_key']
skeleton = raw[f'{key}__joints24'][:, :22].reshape(-1, 66)
# 與 figure_skating/train.pkl 裡 video_name 為 468401272673533989_0 的 coordinates 完全相同
```

要從 SMPL 參數重算，用 HybrIK 倉庫裡的 SMPL 層（`hybrik/models/layers/smpl/SMPL.py`，模型檔 `basicModel_neutral_lbs_10_207_0_v1.0.0.pkl`，來自 SMPL 官方，要自己依授權下載，不附在這裡）：

```python
aa = raw[f'{key}__pose_axis_angle'].reshape(-1, 72)
out = smpl_layer(pose_axis_angle=torch.tensor(aa[:, 3:]),
                 betas=torch.tensor(raw[f'{key}__betas']),
                 global_orient=torch.tensor(aa[:, :3]),
                 transl=None, return_verts=False)       # transl=None 時骨盆會被移到原點
skeleton = (out.joints / 2.2)[:, :22].reshape(-1, 66)   # 取 24 個關節的前 22 個
```

這就是 `max_err_smpl_recompute` 的算法。

## 驗證結果

誤差都是絕對差，單位同釋出骨架（頭到腳約 0.6）。

- 351 個片段與 4 個標準動作的釋出骨架，與 `joints24` 前 22 個關節逐位元相同（最大差 0.0）。
- 用 SMPL 從旋轉矩陣與 betas 重算：350 個片段的最大差在 7e-6 以下，4 個標準動作在 2e-6 以下。
- 一個例外：片段 `485958815259558181_0`（Lutz，train，41 影格）。用 torch 2.1.0 重算時，與存好的關節最大差 0.707（重複三次結果相同）；用 torch 2.7.1 重算則只差 1.6e-6。這個片段的旋轉向量最大角度是 3.12 弧度，接近 π，可能是旋轉矩陣轉旋轉向量的數值問題（未證實）。存好的關節本身就是釋出骨架，這個片段仍建議用 `joints24`，不要用重算結果。

驗證沒有涵蓋的：沒有拿渲染出來的影片與原影片對照；輸出檔裡沒有記錄用的是哪個 HybrIK 設定檔與權重（欄位內容顯示是帶相機預測的版本）；相機模型只用 `uvd29` 做了一致性檢查，沒有和真實相機比對。

## 拳擊部分：這次沒有附參數

兩個拳擊部分這次沒有附參數（No parameters are included）。

## 已知缺口（花式滑冰）

1. 片段 `485958815259558181_0` 用 torch 2.1.0 從旋轉矩陣重算會對不上存好的關節（用 torch 2.7.1 則對得上，原因未證實，見上）；請用 `joints24`。
2. 輸出檔沒有記錄 HybrIK 的設定檔與權重。
3. 相機是 HybrIK 的固定針孔模型，不是實際相機的校正；沒有鏡頭畸變。
4. 花式滑冰的片段是整支影片的骨架，教練標的錯誤區間（`gt_start_frame` 等）是這支影片影格的索引，與本檔的影格索引一致。

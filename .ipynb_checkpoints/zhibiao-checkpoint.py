import os
import numpy as np
from PIL import Image
import torch
from torchmetrics import Dice, JaccardIndex

# -----------------------
# 数据根目录
# -----------------------
root_dir = "output/MUST/n-musle_s-128_b-4_t-250_sc-linear_BV_E1"  # <-- 修改这里

# 全局 TP、FP、FN 统计所需的存储
pred_all = []
gt_all = []

# -----------------------
# 遍历所有子文件夹
# -----------------------
for folder in sorted(os.listdir(root_dir)):
    folder_path = os.path.join(root_dir, folder)
    if not os.path.isdir(folder_path):
        continue

    pd_path = os.path.join(folder_path, "pd.png")
    gt_path = os.path.join(folder_path, "gt.png")

    if not (os.path.exists(pd_path) and os.path.exists(gt_path)):
        print(f"跳过：缺失图像 {folder}")
        continue

    # ---- 读取图像 ----
    pd = np.array(Image.open(pd_path).convert("L"))
    gt = np.array(Image.open(gt_path).convert("L"))

    # ---- 二值化 ----
    pd_bin = (pd > 128).astype(np.uint8)
    gt_bin = (gt > 128).astype(np.uint8)

    # ---- 拉平并存入全局列表 ----
    pred_all.append(pd_bin.flatten())
    gt_all.append(gt_bin.flatten())

# -----------------------
# 拼接所有像素 (global-level)
# -----------------------
pred_all = torch.tensor(np.concatenate(pred_all)).int()
gt_all = torch.tensor(np.concatenate(gt_all)).int()

print("所有像素数量:", pred_all.numel())

# -----------------------
# torchmetrics 全局计算（micro）
# -----------------------
dice_metric = Dice(num_classes=2, average='micro', threshold=0.5)
iou_metric  = JaccardIndex(task='binary')

dice = dice_metric(pred_all, gt_all).item()
iou  = iou_metric(pred_all, gt_all).item()

print("\n====== Global Metrics (Micro-level) ======")
print(f"Global Dice : {dice:.4f}")
print(f"Global mIoU : {iou:.4f}")

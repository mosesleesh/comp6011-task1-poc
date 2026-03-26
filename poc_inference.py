import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
import cv2

# ---- Paths ----
IMG_PATHS   = [
    '/home/22467823/poc/test_image.png',
    '/home/22467823/poc/test_image_2.png',
]
GCNET_CFG   = '/home/22467823/poc/GCNet/gcnet-s_4xb3-120k_cityscapes-1024x1024.py'
GCNET_CKPT  = '/home/22467823/poc/weights/gcnet-s.pth'
DEPTH_CKPT  = '/home/22467823/poc/weights/depth_anything_v2_vits.pth'
DEVICE      = 'cuda:0'
OUT_PATH    = '/home/22467823/poc/poc_result.png'

# ------------------------------------------------------------------ #
# Load models once                                                     #
# ------------------------------------------------------------------ #
print("Loading models...")

from mmseg.apis import init_model, inference_model
seg_model = init_model(GCNET_CFG, GCNET_CKPT, device=DEVICE)

sys.path.insert(0, '/home/22467823/poc/Depth-Anything-V2')
from depth_anything_v2.dpt import DepthAnythingV2
model_cfg = {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]}
depth_model = DepthAnythingV2(**model_cfg)
depth_model.load_state_dict(torch.load(DEPTH_CKPT, map_location='cpu'))
depth_model = depth_model.to(DEVICE).eval()

from ultralytics import YOLO
yolo_model = YOLO('yolov9s.pt')

# Cityscapes 19-class colour palette
PALETTE = [
    [128, 64, 128], [244, 35, 232], [70, 70, 70],   [102, 102, 156],
    [190, 153, 153],[153, 153, 153],[250, 170,  30], [220, 220,   0],
    [107, 142,  35],[152, 251, 152],[70,  130, 180], [220,  20,  60],
    [255,   0,   0],[0,    0, 142], [0,    0,  70],  [0,   60, 100],
    [0,   80, 100], [0,    0, 230], [119,  11,  32],
]

def run_pipeline(img_path):
    orig_bgr = cv2.imread(img_path)
    orig_rgb = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)

    # GCNet-S segmentation
    seg_result = inference_model(seg_model, img_path)
    seg_map    = seg_result.pred_sem_seg.data[0].cpu().numpy()
    seg_color  = np.zeros((seg_map.shape[0], seg_map.shape[1], 3), dtype=np.uint8)
    for label, color in enumerate(PALETTE):
        seg_color[seg_map == label] = color
    seg_resized = cv2.resize(seg_color, (orig_rgb.shape[1], orig_rgb.shape[0]))
    seg_blend   = cv2.addWeighted(orig_rgb, 0.4, seg_resized, 0.6, 0)

    # Depth Anything V2 Small
    depth_map  = depth_model.infer_image(orig_bgr)
    depth_norm = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min())

    # YOLOv9-S detection
    det_results = yolo_model(img_path, device=DEVICE, conf=0.3)[0]
    det_img = orig_rgb.copy()
    for box in det_results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf  = float(box.conf[0])
        cls   = int(box.cls[0])
        label = f"{det_results.names[cls]} {conf:.2f}"
        cv2.rectangle(det_img, (x1, y1), (x2, y2), (255, 100, 0), 2)
        cv2.putText(det_img, label, (x1, max(y1 - 6, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 100, 0), 1)

    return orig_rgb, seg_blend, depth_norm, det_img

# ------------------------------------------------------------------ #
# Run on both images and save 2-row figure                            #
# ------------------------------------------------------------------ #
print("Running pipeline on both images...")
results = []
for i, img_path in enumerate(IMG_PATHS):
    print(f"  Image {i+1}/{len(IMG_PATHS)}: {img_path}")
    results.append(run_pipeline(img_path))

print("Saving figure...")
fig, axes = plt.subplots(2, 4, figsize=(22, 10))

col_titles = ['(a) Input Frame', '(b) GCNet-S\nSegmentation',
              '(c) Depth Anything V2\nDepth Map', '(d) YOLOv9-S\nDetection']

for row, (orig, seg, depth, det) in enumerate(results):
    axes[row][0].imshow(orig)
    axes[row][1].imshow(seg)
    axes[row][2].imshow(depth, cmap='plasma')
    axes[row][3].imshow(det)
    if row == 0:
        for col, title in enumerate(col_titles):
            axes[row][col].set_title(title, fontsize=12)
    axes[row][0].set_ylabel(f'Scene {row+1}', fontsize=11)
    for ax in axes[row]:
        ax.axis('off')

plt.suptitle('Proof-of-Concept: Proposed Perception Pipeline', fontsize=13)
plt.tight_layout()
plt.savefig(OUT_PATH, dpi=150, bbox_inches='tight')
print(f"Done. Saved to {OUT_PATH}")

# ------------------------------------------------------------------ #
# Timing: measure per-frame inference speed                           #
# ------------------------------------------------------------------ #
import time

print("\nMeasuring pipeline FPS (5 runs on first image)...")
times = []
for _ in range(5):
    t0 = time.time()
    inference_model(seg_model, IMG_PATHS[0])
    depth_model.infer_image(cv2.imread(IMG_PATHS[0]))
    yolo_model(IMG_PATHS[0], device=DEVICE, conf=0.3, verbose=False)
    times.append(time.time() - t0)

avg_ms = sum(times) / len(times) * 1000
avg_fps = 1000 / avg_ms
print(f"Average per-frame time: {avg_ms:.1f} ms → {avg_fps:.1f} FPS")
                                                                                                                                                                   
# ------------------------------------------------------------------ #                                                                                               
# Timing: measure per-frame inference speed                           #                                                                                              
# ------------------------------------------------------------------ #                                                                                               
import time                                                                    
                                                                                                                                                                   
print("\nMeasuring pipeline FPS (5 runs on first image)...")                                                                                                         
times = []                                                                     
for _ in range(5):                                                                                                                                                   
  t0 = time.time()                                                                                                                                               
  inference_model(seg_model, IMG_PATHS[0])                                   
  depth_model.infer_image(cv2.imread(IMG_PATHS[0]))                                                                                                                
  yolo_model(IMG_PATHS[0], device=DEVICE, conf=0.3, verbose=False)                                                                                                 
  times.append(time.time() - t0)                                                                                                                                   
                                                                                                                                                                   
avg_ms = sum(times) / len(times) * 1000                                                                                                                              
avg_fps = 1000 / avg_ms                                                                                                                                            
print(f"Average per-frame time: {avg_ms:.1f} ms → {avg_fps:.1f} FPS")                                                                                                

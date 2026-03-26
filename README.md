# COMP6011 Task 1 — Proof-of-Concept Inference

Proof-of-concept implementation for the proposed freight truck ADAS perception module.

## Pipeline
- **GCNet-S** — semantic segmentation (pretrained on Cityscapes)
- **Depth Anything V2 Small** — monocular depth estimation
- **YOLOv9-S** — object detection (pretrained on COCO)

## Environment
- Machine: Curtin University lab PC (`lab232-d03.cs.curtin.edu.au`)
- GPU: NVIDIA GeForce RTX 3060
- Python 3.8, PyTorch 2.0.1+cu118, mmsegmentation 1.2.2

## How to run
```bash
conda activate gcnet
python3 poc_inference.py
```

## Output
`poc_result.png` — 2-row, 4-panel figure showing both input scenes processed
by all three models in parallel.

## Input scenes
Both images are Australian urban/highway driving scenes captured in Perth, WA.

## Model Weights

Download and place in the `weights/` folder before running.

| Model | File | Source |
|-------|------|--------|
| GCNet-S | `gcnet-s.pth` | [Google Drive](https://drive.google.com/file/d/1KersBP95k3b0AELiYlQ1rk4PKUmN-ueu/view?usp=sharing) |
| Depth Anything V2 Small | `depth_anything_v2_vits.pth` | [HuggingFace](https://huggingface.co/depth-anything/Depth-Anything-V2-Small) |
| YOLOv9-S | auto-downloaded by ultralytics on first run | — |

## Model Repositories                                                                                                                                                

| Model | GitHub |                                                                                                                                                   
|-------|--------|                                                                                                                                                 
| GCNet | [gyyang23/GCNet](https://github.com/gyyang23/GCNet) |                
| Depth Anything V2 | [DepthAnything/Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2) |                                                        
| YOLOv9 | [WongKinYiu/yolov9](https://github.com/WongKinYiu/yolov9) |                                                                                               

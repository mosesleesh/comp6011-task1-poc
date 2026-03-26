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

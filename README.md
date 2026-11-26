# SRAF-Net: Robust and Lightweight Small-Object Detection of Wear Particles

PyTorch reference implementation based on the method described in the manuscript **“Robust and Lightweight Small-Object Detection of Wear Particles in Complex Ferrographic Images.”**

## Implemented components

- **SOFE**: high-resolution detail branch with residual preservation, depthwise-separable convolution, SE channel recalibration, and spatial attention with average/max descriptors plus a local gradient cue.
- **AMSF**: multi-resolution feature projection, global-response fusion weights, shared cross-scale context, and scale-specific modulation.
- **Lightweight detection head**: depthwise/pointwise convolutions, CSP-style refinement, and separate box/objectness/classification outputs.
- Three prediction scales (strides 8, 16, 32) and five-class COCO-format data loading.

## Important reproduction note

The manuscript describes the functional design of SOFE, AMSF, and the lightweight head, but it does **not** provide a complete executable specification (full backbone layer table, all channel widths and connection indices, complete numerical equations/hyperparameters for each submodule, or target assignment details). Therefore, this repository is a transparent, runnable engineering implementation consistent with the paper's descriptions—not a claim of bit-for-bit reproduction of the authors' original training code. Choices not specified in the manuscript (for example, width=32, 128 fusion channels, 640-pixel input, and scale assignment thresholds) are implementation defaults and should be reported as such.

The manuscript reports batch size 32, 200 epochs, initial learning rate 0.01, momentum 0.937, and weight decay 0.0005. These defaults are used by `train.py`. The paper reports a 60/20/20 image split; `split_dataset.py` creates a deterministic split with seed 42. The manuscript says random cropping, rotation and flipping are training-only; this reference implementation includes random cropping, horizontal flipping, and 90-degree rotation. The crop scale and box-retention threshold are engineering defaults because the manuscript does not specify them.

## Dataset format

Use one COCO instances JSON file and an image directory. `images[*].file_name` must be relative to the image directory. Each annotation must contain `image_id`, `category_id`, and `bbox` in COCO `[x, y, width, height]` format. Category IDs are remapped to contiguous labels in sorted category-ID order.

Expected categories from the manuscript:

1. fatigue wear particles
2. cutting wear particles
3. severe sliding wear particles
4. oxidation wear particles
5. spherical particles

## Installation

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install a PyTorch build matching your CUDA version from https://pytorch.org/get-started/locally/ if GPU training is required.

## 1. Create train/validation/test splits

```bash
python split_dataset.py \
  --annotations data/annotations/instances_all.json \
  --output data/splits \
  --seed 42
```

The script creates `train.json`, `val.json`, and `test.json` (60%, 20%, 20%). It does not copy image files.

## 2. Train

```bash
python train.py \
  --train-json data/splits/train.json \
  --val-json data/splits/val.json \
  --images data/images \
  --epochs 200 \
  --batch-size 32 \
  --img-size 640 \
  --lr 0.01 \
  --output runs/srafnet
```

Best and latest checkpoints are saved to `runs/srafnet/best.pt` and `runs/srafnet/last.pt`.

## 3. Predict

```bash
python predict.py \
  --weights runs/srafnet/best.pt \
  --source data/test_images \
  --conf 0.25 \
  --iou 0.50 \
  --output runs/predict
```

`--source` can be a single image or a directory. Annotated images are written to the output directory.

## Hardware and reproducibility

The manuscript reports Windows 10, Intel Core i9-10920X, 16 GB RAM, and NVIDIA RTX 3090 Ti. Results such as 96.8% mAP@0.5, 95.2% APsmall, 105.4 FPS, and 11.2 G FLOPs are **reported paper results**, not verified results of this implementation. Reproduce and measure them on the original dataset and hardware before citing them as code outputs.

## Project layout

```text
SRAF-Net/
├── srafnet/
│   ├── modules.py       # SOFE, AMSF, lightweight head
│   ├── model.py         # SRAF-Net network
│   ├── data.py          # COCO dataset loader
│   ├── loss.py          # training loss and scale assignment
│   └── inference.py     # decoding and NMS
├── train.py
├── predict.py
├── split_dataset.py
├── requirements.txt
└── README.md
```

## Citation

If you use this implementation, cite the associated manuscript and clearly distinguish this reference implementation from the authors' original source code if that becomes available.

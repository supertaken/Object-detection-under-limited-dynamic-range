# HDR In-Sensor Detection: Five-Step Code

This repository provides five independent Python scripts that cover the full pipeline, from training the detector to the LDR/HDR comparison:

1. network architecture and training;
2. quantization of the first-layer weights to nine states;
3. fine-tuning with the first layer fixed;
4. LDR/HDR rendering of the input images;
5. detection comparison on the rendered pairs.

Each script performs a single task and communicates with the others through files; there is no shared module.

## 1. Repository layout

```
hdr_sensor_5steps/
├── 01_train_network.py
├── 02_quantize_first_layer.py
├── 03_finetune_fixed_first_layer.py
├── 04_make_ldr_hdr.py
├── 05_compare_detection.py
├── README.md
├── LICENSE
├── .gitignore
└── requirements.txt
```

Neither datasets nor model weights are committed to this repository; see Sections 3 and 6.

## 2. Environment

```bash
conda create -n hdr python=3.10 -y
conda activate hdr
pip install -r requirements.txt
```

The only dependencies are `torch`, `torchvision`, `numpy` and `Pillow`. Inference runs on CPU; training is recommended on a GPU with at least 6 GB of memory.

## 3. Data

### 3.1 Training database: PASCAL VOC2007

Training uses the `trainval` and `test` sets of VOC2007, keeping only the `person` and `car` classes. The database is not included; download it from:

- https://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtrainval_06-Nov-2007.tar
- https://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtest_06-Nov-2007.tar

Extract both archives to `data/VOCdevkit/VOC2007` (the directory should contain `Annotations/`, `JPEGImages/` and `ImageSets/`), then run:

```bash
python 01_train_network.py prepare \
  --voc-root data/VOCdevkit/VOC2007 \
  --out data/voc320
```

This command converts the images to 320×320 and writes `data/voc320/images/train/`, `images/val/` and `labels.json`. The train/val split is fixed by a deterministic random seed.

### 3.2 Evaluation images (external)

The 34 scene images used in steps 4–5 and the 3 main-text scene images are hosted separately from this repository. Download address:

**`[DATABASE_URL_TBD]`** — to be added.

After downloading, place the two folders as follows:

```
data/our_images/     34 scene images (used by steps 4 and 5)
data/body_images/    3 main-text scene images (tunnel, intense glare, high-beam headlights; reference only)
```

The `data/` directory is excluded by `.gitignore`. The 34 images are the only image inputs of steps 4–5; the 3 body images are the source photographs of the main-text demonstration figure and are not read by the scripts.

## 4. The five scripts

### 4.1 `01_train_network.py`: network architecture and training

Builds a Faster R-CNN ResNet-50-FPN V2 detector with a three-class head (background, person, car) at 320×320 input, and trains all parameters.

```bash
# print the architecture only
python 01_train_network.py summary

# VOC2007 -> 320x320 data
python 01_train_network.py prepare --voc-root data/VOCdevkit/VOC2007 --out data/voc320

# train
python 01_train_network.py train --data data/voc320 --epochs 8 --batch 8
```

Outputs: `models/float_model.pth` (best validation epoch) and `models/float_train_history.json`.

### 4.2 `02_quantize_first_layer.py`: nine-state quantization of the first layer

Reads the floating-point first-layer model, searches a per-output-channel scale for `backbone.body.conv1.weight`, rounds the weights and clips them to the nine integer states −4 … +4.

```bash
python 02_quantize_first_layer.py --ckpt models/float_model.pth --out models
```

Outputs: `models/q9_model.pth`, `models/quant_info.json` and `models/conv1_weights.json`.

### 4.3 `03_finetune_fixed_first_layer.py`: fine-tuning with a fixed first layer

Loads the nine-state first-layer model, sets `conv1.weight.requires_grad` to `False`, and trains only the FPN, RPN and detection head. After training it verifies that the first layer has not changed.

```bash
python 03_finetune_fixed_first_layer.py --data data/voc320 --epochs 8 --batch 8
```

Outputs: `models/q9_finetuned.pth` and `models/q9_train_history.json`.

### 4.4 `04_make_ldr_hdr.py`: local LDR/HDR rendering of input images

For each input image, the script locates the highest-confidence person/car box and centers the local light spot on that target; at a fixed exposure it generates four levels (L1–L4) of LDR and HDR renderings.

```bash
python 04_make_ldr_hdr.py --src data/our_images --out outputs/light
# skip the detector and use a central focus box
python 04_make_ldr_hdr.py --src data/our_images --out outputs/light --no-detector
```

Outputs: `outputs/light/L1_ldr` … `L4_hdr/` and `stats.json`. By default the script reads `models/q9_finetuned.pth`.

### 4.5 `05_compare_detection.py`: LDR/HDR detection comparison

Reads the LDR/HDR images from step 4 and the focus boxes in `stats.json`, runs detection for every image, level and rendering, and reports the number of detections, the retention rate and the mean IoU.

```bash
python 05_compare_detection.py --light outputs/light --out outputs/compare
# also save annotated comparison images
python 05_compare_detection.py --light outputs/light --out outputs/compare --save-images
```

Outputs: `outputs/compare/comparison.json`, `summary.csv` and, optionally, `images/`.

## 5. Full pipeline

```bash
# 1) data and training
python 01_train_network.py prepare --voc-root data/VOCdevkit/VOC2007 --out data/voc320
python 01_train_network.py train --data data/voc320 --epochs 8 --batch 8

# 2) nine-state quantization of the first layer
python 02_quantize_first_layer.py --ckpt models/float_model.pth --out models

# 3) fine-tuning with the first layer fixed
python 03_finetune_fixed_first_layer.py --data data/voc320 --epochs 8 --batch 8

# 4) LDR/HDR rendering
python 04_make_ldr_hdr.py --src data/our_images --out outputs/light

# 5) detection comparison
python 05_compare_detection.py --light outputs/light --out outputs/compare --save-images
```

The default output of each step is the default input of the next one. Run all commands from the repository root.

## 6. Model weights

No pretrained or trained weights are included in this repository; every `*.pth` file is excluded by `.gitignore`. Running steps 1–3 generates them in `models/`:

| File | Produced by |
|---|---|
| `models/float_model.pth` | step 1 |
| `models/q9_model.pth` | step 2 |
| `models/q9_finetuned.pth` | step 3 |

Steps 4 and 5 read `models/q9_finetuned.pth` by default. To run only steps 4–5, complete the training in steps 1–3 first.

## 7. Notes

- The five scripts are independent and share no module; each performs exactly one task.
- Steps 1 and 3 are single-run, single-seed training.
- The 34 evaluation images and the 3 body images are not part of this repository; see Section 3.2. They are not used for training.
- The LDR/HDR renderings in step 4 are synthetic local light spots at a fixed exposure, not acquisitions from a real HDR sensor.
- The retention rate in step 5 depends on the focus boxes written by step 4; with `--no-detector` the focus box is the image center.
- All relative paths are resolved against the current working directory; run the scripts from the repository root.

## License

MIT License; see `LICENSE`. VOC2007 remains under its original terms.

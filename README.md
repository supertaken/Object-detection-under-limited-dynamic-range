# HDR 感存算一体检测：五步代码

本项目按功能拆成五个彼此独立的 Python 脚本，覆盖从网络训练到 LDR/HDR 对照检测的完整流程：

1. 识别网络架构与训练；
2. 第一层权重收敛到 9 个态并输出；
3. 第一层固定后的重新微调；
4. 输入图像的高低动态处理；
5. 使用对照输入图像的检测结果。

每个脚本只完成一件事，脚本之间通过文件传递结果，不依赖公共模块。

## 1. 项目结构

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
├── requirements.txt
└── data/
    ├── our_images/          34 张自有图像（第 4、5 步使用）
    └── body_images/         3 张正文场景图（隧道 / 强光 / 远光灯）
```

训练数据库（VOC2007）和训练得到的模型权重都不随仓库提供，获取方式见第 3、6 节。

## 2. 环境

```bash
conda create -n hdr python=3.10 -y
conda activate hdr
pip install -r requirements.txt
```

依赖只有 `torch`、`torchvision`、`numpy` 和 `Pillow`。CPU 可跑推理，训练建议 ≥ 6 GB 显存。

## 3. 数据

### 3.1 训练数据库：PASCAL VOC2007

训练使用 VOC2007 的 `trainval` 与 `test`，仅保留 `person` 与 `car` 两类。数据库不放在仓库中，请自行下载：

- https://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtrainval_06-Nov-2007.tar
- https://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtest_06-Nov-2007.tar

若官方地址不可用，可用镜像：

- https://hf-mirror.com/datasets/davin11/VOC2007/resolve/main/VOCtrainval_06-Nov-2007.tar
- https://hf-mirror.com/datasets/davin11/VOC2007/resolve/main/VOCtest_06-Nov-2007.tar

解压到 `data/VOCdevkit/VOC2007`（应包含 `Annotations/`、`JPEGImages/`、`ImageSets/`），然后执行：

```bash
python 01_train_network.py prepare \
  --voc-root data/VOCdevkit/VOC2007 \
  --out data/voc320
```

该命令把图像统一为 320×320，生成 `data/voc320/images/train/`、`images/val/` 与 `labels.json`；训练/验证划分由固定随机种子确定。

### 3.2 自有图像：`data/our_images/`

34 张场景原图，只用于第 4、5 步的高低动态处理与检测对照，不参与网络训练。这 34 张原图合计约 230 MB，仓库整体约 240 MB；直接推送到 GitHub 可能较慢，必要时可使用 Git LFS。

### 3.3 正文场景图：`data/body_images/`

正文演示图使用的三张场景原图，文件名为：

| 文件 | 场景 |
|---|---|
| `tunnel.jpg` | 隧道出口 |
| `intense_glare.jpg` | 强光逆光 |
| `high_beam.jpg` | 夜间远光灯 |

这三张图仅作为正文图版的原始素材，五个脚本不会读取；第 4、5 步使用的是 `data/our_images/`。

## 4. 五个脚本

### 4.1 `01_train_network.py`：网络架构与训练

构建 Faster R-CNN ResNet-50-FPN V2，检测头设为背景/行人/汽车三类，输入 320×320，训练全部参数。

```bash
# 只打印网络结构
python 01_train_network.py summary

# VOC2007 -> 320x320 数据
python 01_train_network.py prepare --voc-root data/VOCdevkit/VOC2007 --out data/voc320

# 训练
python 01_train_network.py train --data data/voc320 --epochs 8 --batch 8
```

输出：`models/float_model.pth`（验证集最优一轮）、`models/float_train_history.json`。

### 4.2 `02_quantize_first_layer.py`：第一层 9 态量化

读取浮点首层模型，对 `backbone.body.conv1.weight` 逐输出通道搜索 scale，把权重四舍五入并截断到 −4 … +4 九个整数态。

```bash
python 02_quantize_first_layer.py --ckpt models/float_model.pth --out models
```

输出：`models/q9_model.pth`、`models/quant_info.json`、`models/conv1_weights.json`。

### 4.3 `03_finetune_fixed_first_layer.py`：固定首层微调

加载 9 态首层模型，将 `conv1.weight.requires_grad` 设为 `False`，只训练 FPN、RPN 与检测头；训练结束后校验首层未被更新。

```bash
python 03_finetune_fixed_first_layer.py --data data/voc320 --epochs 8 --batch 8
```

输出：`models/q9_finetuned.pth`、`models/q9_train_history.json`。

### 4.4 `04_make_ldr_hdr.py`：输入图像的高低动态处理

对每张输入图找置信度最高的行人/汽车框，把局部光斑中心对准该目标；在固定曝光下生成 4 档（L1–L4）LDR 与 HDR。

```bash
python 04_make_ldr_hdr.py --src data/our_images --out outputs/light
# 不加载检测模型、只用中心框
python 04_make_ldr_hdr.py --src data/our_images --out outputs/light --no-detector
```

输出：`outputs/light/L1_ldr` … `L4_hdr/` 与 `stats.json`。默认读取 `models/q9_finetuned.pth`。

### 4.5 `05_compare_detection.py`：LDR/HDR 对照检测

读取第 4 步的 LDR/HDR 图像与 `stats.json` 中的 focus 框，逐图、逐档、逐读出执行检测，统计检出数、保留率与平均 IoU。

```bash
python 05_compare_detection.py --light outputs/light --out outputs/compare
# 同时保存带框对照图
python 05_compare_detection.py --light outputs/light --out outputs/compare --save-images
```

输出：`outputs/compare/comparison.json`、`summary.csv`、`images/`（可选）。

## 5. 完整流程

```bash
# 1) 数据与训练
python 01_train_network.py prepare --voc-root data/VOCdevkit/VOC2007 --out data/voc320
python 01_train_network.py train --data data/voc320 --epochs 8 --batch 8

# 2) 第一层 9 态量化
python 02_quantize_first_layer.py --ckpt models/float_model.pth --out models

# 3) 固定第一层并微调
python 03_finetune_fixed_first_layer.py --data data/voc320 --epochs 8 --batch 8

# 4) 高低动态处理
python 04_make_ldr_hdr.py --src data/our_images --out outputs/light

# 5) 对照检测
python 05_compare_detection.py --light outputs/light --out outputs/compare --save-images
```

每一步的默认输出就是下一步的默认输入；请始终在项目根目录执行命令。

## 6. 模型权重

仓库中**不包含任何预训练或训练好的权重文件**（`.pth` 均被 `.gitignore` 排除）。按第 5 节的第 1–3 步运行即可在 `models/` 下生成：

| 文件 | 来源 |
|---|---|
| `models/float_model.pth` | 01 运行生成 |
| `models/q9_model.pth` | 02 运行生成 |
| `models/q9_finetuned.pth` | 03 运行生成 |

第 4、5 步默认读取 `models/q9_finetuned.pth`。若只想运行第 4、5 步，需要先完成第 1–3 步的训练。

## 7. 说明

- 五个脚本相互独立，没有公共模块；每个脚本只完成一项任务。
- `01` 与 `03` 均为单次、单随机种子训练。
- `data/our_images/` 与 `data/body_images/` 不参与训练；前者用于第 4、5 步，后者仅作正文图版素材。
- 第 4 步的 LDR/HDR 是同一曝光下的合成局部光斑，不是真实 HDR 传感器采集。
- 第 5 步的保留率依赖第 4 步写入的 focus 框；使用 `--no-detector` 时 focus 为中心框。
- 所有相对路径均相对于当前工作目录，建议在项目根目录执行。

## License

MIT License，见 `LICENSE`。VOC2007 数据仍遵循其原始条款。

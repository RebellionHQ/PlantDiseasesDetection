# 🌿 Plant Doctor

A plant disease detection app that identifies the plant, the most likely disease, and the model's confidence from a photo of a leaf. Users can take a picture with the camera or pick an existing image.

Built with **Python**, **Flet**, and **PyTorch**, and runs as a web app in the browser.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Flet](https://img.shields.io/badge/UI-Flet-00B4D8)
![PyTorch](https://img.shields.io/badge/Model-PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Status](https://img.shields.io/badge/status-MVP-2F7D4F)

## Project Information

| | |
|---|---|
| **University** | Brest State Technical University |
| **Department** | IIT |
| **Discipline** | Applied Intelligent Systems |
| **Group** | AI-26 (ИИ-26) |
| **Students** | D. A. Rubtsov, M. A. Pilipuk |

---

## Features

- **Camera and gallery** — capture a leaf directly in the app or pick a photo from the gallery.
- **Preview** — the selected photo is shown on screen and can be replaced with another one.
- **Classification** — MobileNetV2 trained on real plant photos with complex backgrounds. The checkpoint defines the class list; the current run has 11 diseases across 7 crops.
- **Top-3 predictions** — the result shows the class, confidence, and the three most likely options.
- **Confidence threshold** — predictions below 50% are shown as "Unknown / No reliable match"; override with `PLANT_MIN_CONFIDENCE`.
- **Input photo checks** — the app warns when an image is too dark, overexposed, blurry, or too small.
- **Analysis history** — the last 50 results are stored with the photo, date, class, confidence, and source.
- **Help screen** — a list of supported plants and photo tips; tap a plant card to see its diseases.
- **Error handling** — corrupted files, an unavailable camera, and other issues are reported with clear messages.

---

## How It Works

```mermaid
flowchart LR
    A["Camera / Gallery"] --> B["Image loading<br/>PIL + EXIF"]
    B --> C{"Quality check"}
    C -->|Passed| D["MobileNetV2<br/>224 × 224"]
    C -->|Issues found| E["Dialog:<br/>choose another / analyze anyway"]
    E -->|Analyze| D
    D --> F{"Confidence ≥ 50%?"}
    F -->|Yes| G["Class · confidence · Top-3"]
    F -->|No| H["Unknown / No reliable match"]
    G --> I["History<br/>JSON + thumbnail"]
    H --> I
```

1. The image is loaded with Pillow, EXIF orientation is applied, and it is converted to RGB.
2. A fast heuristic quality check runs.
3. The photo is resized to 224×224 and normalized the same way as during training.
4. MobileNetV2 outputs probabilities for the classes stored in the checkpoint.
5. If the top confidence is below 50%, the result is replaced with "Unknown / No reliable match".
6. The result is displayed in a card and saved to history.

---

## Supported Plants

The current checkpoint covers 7 crops: Apple, Citrus, Cucumber, Grape, Soybean, Tomato, Wheat.

Class names are stored in the checkpoint, so predictions and the Plants tab stay in sync automatically. Healthy and `Background_without_leaves` classes are not part of this dataset; low-confidence photos are reported as unknown instead.

---

## Quick Start

### Requirements

- Python **3.10+**
- pip
- About 2–3 GB of free space for PyTorch and dependencies

### Installation

```bash
git clone https://github.com/RebellionHQ/PlantDiseasesDetection.git
cd PlantDiseasesDetection

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r gui/requirements.txt
```

### Run

From the repository root:

```bash
python gui/main.py
```

The app opens in your browser at **http://127.0.0.1:8550**. The server listens on `0.0.0.0` by default, so a phone on the same network can reach it at `http://<computer-ip>:8550`. Use `PLANT_HOST` and `PLANT_PORT` to override the address.

> **Camera in the browser** requires a secure context: `localhost` or HTTPS. A plain HTTP address on a local network, such as `http://192.168.x.x:8550`, is blocked by browsers even though the page opens — use HTTPS (for example a tunnel), open the app on `localhost`, or use the **Gallery** button. The analysis result is the same. Keep `flet` and `flet-camera` at 1.1.4 or newer: older versions can fail on web with a `Null check operator used on a null value` error from the Flutter camera plugin.

---

## Usage

1. Click **Camera** to take a photo or **Gallery** to choose a file.
2. If the photo is too dark, too bright, blurry, or too small, a dialog explains the issue. You can choose another photo or click **Analyze anyway**.
3. Wait for the result: the app shows the plant, disease, confidence, and Top-3 predictions. If confidence is below 50%, the result is marked as unknown, while the Top-3 candidates stay visible.
4. Every successful analysis is saved to the **History** tab, which keeps the last 50 entries.
5. The **Plants** tab lists supported plants and photo tips.

History is stored locally:

- by default at `~/.plant_doctor/history.json`;
- the path can be overridden with the `PLANT_APP_DATA` environment variable.

---

## Project Structure

```text
.
├── gui/
│   ├── main.py           # Flet UI and user flows
│   ├── classifier.py     # image loading and model wrapper
│   ├── image_quality.py  # resolution, brightness, and sharpness checks
│   ├── history.py        # local analysis history
│   └── requirements.txt  # app dependencies
│
├── model/
│   ├── model.py          # MobileNetV2 architecture and weight loading
│   ├── model_api.py      # inference: class, confidence, Top-3
│   ├── dataset.py        # dataset loading and augmentations
│   ├── train.py          # training and fine-tuning
│   └── weights/
│       └── model.pth     # trained weights
│
├── README.md             # English documentation
└── README.ru.md          # Russian documentation
```

---

## Model

| Parameter | Value |
|---|---|
| Architecture | MobileNetV2 (ImageNet pretrained) |
| Classes | 11 diseases / 7 crops in the current run |
| Input | 224 × 224, ImageNet normalization |
| Batch size | 32 |
| Optimizer | AdamW, 1e-3 head → 5e-5 fine-tuning (latest run) |
| Epochs | 8 head + 10 fine-tuning (latest run) |
| Device | CUDA if available, otherwise CPU |
| Weights | `model/weights/model.pth` |
| Result | Best val 88.6%, test 88.3% (current run) |

The checkpoint contains `model_state_dict` and `class_names`, so the class list does not have to be maintained separately.

### Training

The dataset is not included in the repository. Training expects a local `data/` folder with this layout:

```text
data/
├── Metadata.csv
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── annotations/
    ├── train/
    ├── val/
    └── test/
```

`Metadata.csv` supplies `Plant`, `Disease`, `Index`, and `Split`. Class names are built as `Plant___disease`. Classes with fewer than `MIN_TRAIN_IMAGES` training images are dropped; the current model used a threshold of 100. Binary masks in `annotations/` are used for lesion crop and copy-paste augmentation during training only.

Run training from the repository root:

```bash
pip install tqdm
python model/train.py \
    --data data \
    --weights model/weights/model.pth \
    --epochs 8 \
    --fine-tune-epochs 10 \
    --batch-size 32 \
    --workers 8 \
    --lr 0.001 \
    --fine-tune-lr 0.00005
```

The script trains the head, fine-tunes the full network, and saves the best weights to `model/weights/model.pth`. For Google Colab, copy the code and dataset to the VM first so training does not read from Drive.

---

## Technologies

- [Flet](https://flet.dev/) — cross-platform UI in Python
- [PyTorch](https://pytorch.org/) and [torchvision](https://pytorch.org/vision/) — training and inference
- [Pillow](https://python-pillow.org/) — image processing
- [NumPy](https://numpy.org/) — brightness and sharpness analysis
- [flet-camera](https://pypi.org/project/flet-camera/) — camera access

---

<p align="center">
  Brest State Technical University · Department of Intelligent Information Technologies<br>
  Group AI-26 (ИИ-26) · D. A. Rubtsov and M. A. Pilipuk · 2026
</p>

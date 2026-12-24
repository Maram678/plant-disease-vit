# Plant Disease Classification with a Vision Transformer

A compact Vision Transformer (ViT) that identifies 38 crop and disease combinations from leaf photos, trained from random initialisation on PlantVillage. It includes training, evaluation, single-image prediction and a FastAPI service.

**Test accuracy: 82.65% · Macro F1: 0.792** after two epochs, with 0.92M parameters and no pretrained weights.

## Problem

Crop diseases often show on the leaves first, and identifying them takes expertise that isn't always nearby. This project classifies a leaf photo by crop and disease, the kind of model that could support a first-pass screening tool. It is a learning project and has not been validated on field photos.

## How it works

```mermaid
flowchart LR
    A[Leaf image<br/>224 x 224] --> B[196 patches<br/>16 x 16]
    B --> C[Linear projection<br/>128-d]
    C --> D[Add CLS token and<br/>learned positions]
    D --> E[6 pre-norm<br/>encoder blocks]
    E --> F[CLS token]
    F --> G[38 classes]
```

| Setting | Value |
|---|---|
| Patch size / embedding | 16 / 128 |
| Encoder blocks / heads / MLP width | 6 / 4 / 256 |
| Optimiser | AdamW, learning rate 3e-4, weight decay 1e-4 |
| Loss | Cross-entropy with inverse-frequency class weights |
| Batch size / epochs | 64 / 2 |
| Augmentation (training only) | Horizontal flip, rotation up to 15° |

The patch embedding, encoder block and full model are written by hand in [`model.py`](src/plant_vit/model.py). The attention operation itself uses PyTorch's `nn.MultiheadAttention`.

## Dataset

PlantVillage, colour images: 54,305 photos in 38 classes, from 152 to 5,507 images per class. The data is split 70/15/15 (38,013 / 8,146 / 8,146) with stratification and a fixed seed, and class weights come from the training split only.

The dataset is not included here. Download PlantVillage from Kaggle, check its licence terms, and arrange the colour images with one folder per class:

```
data/plantvillage/
├── Apple___Apple_scab/
├── Apple___Black_rot/
└── ...
```

## Results

Recorded in the original Kaggle run on the held-out test set of 8,146 images:

| Metric | Value |
|---|---|
| Accuracy | 0.8265 |
| Macro precision / recall / F1 | 0.7822 / 0.8270 / 0.7920 |
| Weighted F1 | 0.8288 |

| Epoch | Train accuracy | Validation accuracy |
|---|---|---|
| 1 | 0.5133 | 0.6871 |
| 2 | 0.7591 | 0.8226 |

![Per-class F1 on the test split](assets/per_class_f1.png)

Corn common rust (F1 0.99) and healthy corn (0.99) are the easiest classes. The weakest include apple cedar rust (0.51), healthy raspberry (0.58) and tomato early blight (0.61).

This repository is a refactor of that notebook with the same architecture, split and hyperparameters. The full training run has not been repeated with the refactored code, so expect small differences.

## Getting started

Requires Python 3.10 or later. A GPU is strongly recommended for training.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

```bash
# Train (settings are in configs/default.yaml)
python -m plant_vit.train --config configs/default.yaml

# Evaluate the best checkpoint on the test split
python -m plant_vit.evaluate --checkpoint outputs/best.pt

# Classify one image
python -m plant_vit.predict leaf.jpg --checkpoint outputs/best.pt

# Run the tests (synthetic images, no download needed)
pytest
```

### API

```bash
uvicorn plant_vit.api:app
curl -F "file=@leaf.jpg" http://localhost:8000/predict
```

With Docker, after training:

```bash
docker build -t plant-disease-vit .
docker run -p 8000:8000 -v "$(pwd)/outputs:/models" plant-disease-vit
```

## Limitations

- **Controlled photos:** PlantVillage images show single leaves on plain backgrounds, so accuracy on field photos is likely to be lower.
- **Possible overlap:** the dataset can contain several photos of the same leaf. The split is by image, so related photos may fall in different sets and make the results optimistic.
- **Short training:** validation accuracy was still rising after the second epoch.

## Next steps

- Train for longer with a warm-up and cosine schedule
- Compare with a pretrained ViT and a CNN baseline
- Split by leaf, and test on field photos
- Visualise attention maps

## Source

Refactored from my Kaggle notebook, [VIT_PlantDisease](https://www.kaggle.com/code/maramkhalid67/vit-plantdisease). The notebook is currently private on Kaggle, so the link opens only once it is made public.

## Licence

Released under the [MIT License](LICENSE).

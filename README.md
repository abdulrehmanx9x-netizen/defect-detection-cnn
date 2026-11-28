# Surface Defect Detection: CNN, Transfer Learning and Grad-CAM

Classifies industrial surface defects (e.g. scratches, inclusions, patches) with a small CNN trained from scratch and an ImageNet-pretrained ResNet18, then explains predictions with Grad-CAM heatmaps.

**Why this matters:** automated visual inspection reduces scrap and manual QC cost in manufacturing. Explainability (Grad-CAM) helps engineers trust where the model is looking.

## Approach
- `ImageFolder` pipeline with augmentation (flips, small rotations), grayscale to 3-channel.
- Two models: `small_cnn` (4 conv blocks, from scratch) vs `resnet18` (transfer learning, fine-tuned end to end).
- AdamW + cosine LR schedule, best checkpoint chosen on validation accuracy.
- Test report: accuracy, macro-F1, per-class precision/recall, confusion matrix.
- **Grad-CAM** overlays saved to `reports/`.

## Data
[NEU Surface Defect Database (NEU-CLS)](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database), 6 defect classes. Or [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) for a harder task.

```bash
python split_dataset.py --src raw/NEU-CLS --dst data    # builds data/train|val|test
```

## Run
```bash
pip install -r requirements.txt
python train.py --data data --model small_cnn --epochs 20 --size 128
python train.py --data data --model resnet18  --epochs 15 --size 224
python train.py --demo --model small_cnn --epochs 5       # synthetic smoke test only
```
A GPU is recommended (Google Colab / Kaggle notebooks are free). Pretrained ResNet18 weights download automatically on the first real run.

## Results
> Fill in after running on the real dataset (from `reports/results_*.json`).

| Model | Test accuracy | Macro-F1 |
|---|---|---|
| Small CNN (scratch) | | |
| ResNet18 (pretrained) | | |

Add your Grad-CAM image from `reports/gradcam_resnet18.png` here: `![gradcam](reports/gradcam_resnet18.png)`

## Tech
Python, PyTorch, torchvision, scikit-learn, matplotlib.

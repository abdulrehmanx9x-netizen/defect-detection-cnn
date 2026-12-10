# Surface Defect Detection: CNN, Transfer Learning and Grad-CAM

**Live demo:** https://steel-defect-detector.streamlit.app/ (upload a steel surface image to get the ResNet18 prediction and Grad-CAM heatmap; app code is in `demo/`).

Classifies hot-rolled steel surface defects with a small CNN trained from scratch and an ImageNet-pretrained ResNet18, then explains predictions with Grad-CAM heatmaps.

**Why this matters:** automated visual inspection reduces scrap and manual QC cost in manufacturing. Explainability (Grad-CAM) helps engineers trust where the model is looking.

## Approach
- `ImageFolder` pipeline with augmentation (flips, small rotations), grayscale to 3-channel.
- Two models: `small_cnn` (4 conv blocks, from scratch) vs `resnet18` (transfer learning, fine-tuned end to end).
- AdamW + cosine LR schedule, best checkpoint chosen on validation accuracy.
- Test report: accuracy, macro-F1, per-class precision/recall, confusion matrix.
- **Grad-CAM** overlays are written to `reports/` by `train.py`.

## Data
NEU Surface Defect Database (NEU-CLS): 1,800 grayscale 200x200 images of hot-rolled steel strip, 6 defect classes with 300 images each (crazing, inclusion, patches, pitted surface, rolled-in scale, scratches). It is loaded from the open community Hugging Face mirror [`newguyme/neu_cls`](https://huggingface.co/datasets/newguyme/neu_cls) (1,440 train / 360 test, no login needed).

The mirror stores labels as integers 0 to 5 without names, so results below use class indices c0 to c5. I held out 15% of the train split for validation (seed 42), giving **1,224 train / 216 val / 360 test** (60 test images per class).

```python
from datasets import load_dataset
import os, random
d = load_dataset('newguyme/neu_cls'); tr, te = d['train'], d['test']
idx = list(range(len(tr))); random.Random(42).shuffle(idx); nv = int(0.15 * len(idx))
save = lambda ds, i, sp: (os.makedirs('data/%s/c%d' % (sp, ds[i]['label']), exist_ok=True), ds[i]['image'].convert('RGB').save('data/%s/c%d/%d.png' % (sp, ds[i]['label'], i)))
[save(tr, i, 'val') for i in idx[:nv]]; [save(tr, i, 'train') for i in idx[nv:]]; [save(te, i, 'test') for i in range(len(te))]
```

The original dataset is by Song and Yan (Northeastern University); see the [NEU database page](https://faculty.neu.edu.cn/songkc/en/zdylm/263265/list/index.htm) for terms of use.

## Run
```bash
pip install -r requirements.txt
python train.py --data data --model small_cnn --epochs 25 --size 128
python train.py --data data --model resnet18  --epochs 15 --size 224
python train.py --demo --model small_cnn --epochs 5       # synthetic smoke test only
```
A GPU is recommended (a free Colab T4 was used). Pretrained ResNet18 weights download automatically on the first real run. (The `pretrained` field in the small CNN's results JSON is a reporting quirk: that model is always trained from scratch.)

## Results
Test set of 360 images, single run (seed 42), Colab T4 GPU.

| Model | Test accuracy | Macro-F1 |
|---|---|---|
| Small CNN (scratch, 128px, 25 epochs) | 0.992 | 0.992 |
| ResNet18 (pretrained, 224px, 15 epochs) | 1.000 | 1.000 |

**Takeaways and caveats**
- Both models are close to ceiling. The small CNN misclassified 3 of 360 images (c1 vs c3 and c1 vs c5); ResNet18 made no errors.
- With 360 test images, one image is 0.28 percentage points, so the gap between the two models is only 3 images. It is a single seed with no confidence intervals, so I would not claim ResNet18 is clearly better.
- NEU-CLS is a small, well-studied benchmark and relatively easy. A perfect score here does not mean production-ready: real lines have shifting lighting, new defect types and class imbalance. MVTec AD or a plant's own data would be the harder next test.

## Tech
Python, PyTorch, torchvision, scikit-learn, matplotlib, Hugging Face datasets.

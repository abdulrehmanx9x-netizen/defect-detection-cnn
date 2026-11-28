"""Surface-defect classification: small CNN from scratch vs. transfer learning (ResNet18),
with Grad-CAM explanations.

Expected folder layout (torchvision ImageFolder):
    data/train/<class_name>/*.jpg
    data/val/<class_name>/*.jpg
    data/test/<class_name>/*.jpg
Use scripts/split_dataset.py to build it from a flat class-per-folder dataset (e.g. NEU-CLS).

Usage:
    python src/train.py --data data --model resnet18 --epochs 15
    python src/train.py --demo                      # synthetic smoke test
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, models, transforms

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class SmallCNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 128))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def build_model(name, n_classes, pretrained):
    if name == "small_cnn":
        return SmallCNN(n_classes)
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    m = models.resnet18(weights=weights)
    m.fc = nn.Linear(m.fc.in_features, n_classes)
    return m


class SyntheticDefects(Dataset):
    """Smoke-test data: textured images with class-specific marks. NOT a real benchmark."""

    def __init__(self, n=240, size=64, n_classes=4, seed=0):
        rng = np.random.default_rng(seed)
        self.x, self.y = [], []
        for i in range(n):
            c = i % n_classes
            img = rng.normal(0.5, 0.05, (size, size)).astype(np.float32)
            if c == 1:
                img[rng.integers(5, size - 5), :] += 0.5            # horizontal scratch
            elif c == 2:
                img[:, rng.integers(5, size - 5)] += 0.5            # vertical scratch
            elif c == 3:
                r, q = rng.integers(8, size - 8, 2); img[r - 4:r + 4, q - 4:q + 4] += 0.5  # blob
            self.x.append(np.clip(np.stack([img] * 3), 0, 1))
            self.y.append(c)
        self.classes = [f"class_{i}" for i in range(n_classes)]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = torch.tensor(self.x[i])
        x = (x - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]
        return x, self.y[i]


def make_loaders(args):
    if args.demo:
        tr, va, te = SyntheticDefects(240, seed=0), SyntheticDefects(80, seed=1), SyntheticDefects(80, seed=2)
        classes = tr.classes
    else:
        size = args.size
        train_tf = transforms.Compose([transforms.Resize((size, size)), transforms.RandomHorizontalFlip(),
                                       transforms.RandomVerticalFlip(), transforms.RandomRotation(10),
                                       transforms.Grayscale(3), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
        eval_tf = transforms.Compose([transforms.Resize((size, size)), transforms.Grayscale(3),
                                      transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
        tr = datasets.ImageFolder(os.path.join(args.data, "train"), train_tf)
        va = datasets.ImageFolder(os.path.join(args.data, "val"), eval_tf)
        te = datasets.ImageFolder(os.path.join(args.data, "test"), eval_tf)
        classes = tr.classes
    mk = lambda d, s: DataLoader(d, batch_size=args.batch, shuffle=s, num_workers=0)
    return mk(tr, True), mk(va, False), mk(te, False), classes


def run_epoch(model, loader, device, opt=None):
    train = opt is not None
    model.train(train)
    total, correct, loss_sum = 0, 0, 0.0
    with torch.set_grad_enabled(train):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            loss = F.cross_entropy(out, yb)
            if train:
                opt.zero_grad(); loss.backward(); opt.step()
            loss_sum += loss.item() * len(yb)
            correct += (out.argmax(1) == yb).sum().item()
            total += len(yb)
    return loss_sum / total, correct / total


def grad_cam(model, x, target_layer, class_idx=None):
    """Grad-CAM heatmap for a single image tensor [1,3,H,W]."""
    feats, grads = [], []
    h1 = target_layer.register_forward_hook(lambda m, i, o: feats.append(o))
    h2 = target_layer.register_full_backward_hook(lambda m, gi, go: grads.append(go[0]))
    model.eval()
    out = model(x)
    class_idx = int(out.argmax(1)) if class_idx is None else class_idx
    model.zero_grad()
    out[0, class_idx].backward()
    h1.remove(); h2.remove()
    w = grads[0].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * feats[0]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.detach().cpu().numpy(), class_idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--model", choices=["small_cnn", "resnet18"], default="resnet18")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)

    train_dl, val_dl, test_dl, classes = make_loaders(args)
    pretrained = (not args.demo) and (not args.no_pretrained)
    model = build_model(args.model, len(classes), pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)

    best_acc, best_state = 0.0, None
    for ep in range(args.epochs):
        tl, ta = run_epoch(model, train_dl, device, opt)
        vl, va = run_epoch(model, val_dl, device)
        sched.step()
        print(f"epoch {ep + 1:2d} train_loss={tl:.3f} train_acc={ta:.3f} val_loss={vl:.3f} val_acc={va:.3f}")
        if va > best_acc:
            best_acc, best_state = va, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    torch.save(model.state_dict(), os.path.join(args.out, f"{args.model}.pt"))

    # ---- test evaluation
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for xb, yb in test_dl:
            ps += model(xb.to(device)).argmax(1).cpu().tolist(); ys += yb.tolist()
    report = classification_report(ys, ps, target_names=classes, output_dict=True, zero_division=0)
    cm = confusion_matrix(ys, ps)
    summary = {"data": "synthetic-demo" if args.demo else args.data, "model": args.model, "pretrained": pretrained,
               "epochs": args.epochs, "val_acc_best": best_acc, "test_acc": report["accuracy"],
               "macro_f1": report["macro avg"]["f1-score"]}
    with open(os.path.join(args.out, f"results_{args.model}.json"), "w") as f:
        json.dump({"summary": summary, "per_class": report, "confusion_matrix": cm.tolist()}, f, indent=2)
    print(json.dumps(summary, indent=2))

    # ---- Grad-CAM on a few test images
    layer = model.features[-1][0] if args.model == "small_cnn" else model.layer4[-1].conv2
    xs, _ = next(iter(test_dl))
    n = min(4, len(xs))
    fig, axes = plt.subplots(2, n, figsize=(3 * n, 6))
    for i in range(n):
        x = xs[i:i + 1].to(device).requires_grad_(True)
        cam, c = grad_cam(model, x, layer)
        img = (xs[i] * torch.tensor(STD)[:, None, None] + torch.tensor(MEAN)[:, None, None]).clamp(0, 1)
        axes[0, i].imshow(img.permute(1, 2, 0)); axes[0, i].set_title(f"pred: {classes[c]}"); axes[0, i].axis("off")
        axes[1, i].imshow(img.permute(1, 2, 0)); axes[1, i].imshow(cam, cmap="jet", alpha=0.45); axes[1, i].axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, f"gradcam_{args.model}.png"), dpi=130)


if __name__ == "__main__":
    main()

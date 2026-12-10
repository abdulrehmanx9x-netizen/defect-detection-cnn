"""Streamlit demo: steel surface defect classification (ResNet18) with Grad-CAM.

Model: ImageNet-pretrained ResNet18 fine-tuned on NEU-CLS (6 hot-rolled steel defect classes).
Training code and results: https://github.com/abdulrehmanx9x-netizen/defect-detection-cnn
"""
import glob
import io
import os

import matplotlib
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

matplotlib.use("Agg")
from matplotlib import cm  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
# Half-precision weights (about 22 MB) are stored in 7 small pieces: resnet18_fp16.pt.part00 ... part06
PARTS = sorted(glob.glob(os.path.join(HERE, "resnet18_fp16.pt.part*")))
N_CLASSES = 6
SIZE = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

# The training data stores labels as integers 0-5 (c0..c5), so the demo shows c0..c5.
LABELS = [f"c{i}" for i in range(N_CLASSES)]

preprocess = transforms.Compose([
    transforms.Resize((SIZE, SIZE)),
    transforms.Grayscale(3),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, N_CLASSES)
    buf = io.BytesIO(b"".join(open(p, "rb").read() for p in PARTS))
    state = torch.load(buf, map_location="cpu")
    state = {k: (v.float() if v.is_floating_point() else v) for k, v in state.items()}  # fp16 -> fp32
    model.load_state_dict(state)
    return model.eval()


def grad_cam(model, x):
    """Grad-CAM heatmap and class probabilities for one image tensor [1,3,H,W]."""
    layer = model.layer4[-1].conv2  # same layer used for Grad-CAM in train.py
    feats, grads = [], []
    h1 = layer.register_forward_hook(lambda m, i, o: feats.append(o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.append(go[0]))
    try:
        with torch.enable_grad():
            x = x.clone().requires_grad_(True)
            out = model(x)
            class_idx = int(out.argmax(1))
            model.zero_grad()
            out[0, class_idx].backward()
    finally:
        h1.remove()
        h2.remove()
    w = grads[0].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * feats[0]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    probs = F.softmax(out.detach(), dim=1)[0].numpy()
    return cam.detach().numpy(), probs


def explain(model, image):
    image = image.convert("RGB")
    x = preprocess(image).unsqueeze(0)
    cam, probs = grad_cam(model, x)
    base = np.asarray(image.convert("L").resize((SIZE, SIZE)).convert("RGB"), dtype=np.float32) / 255.0
    heat = cm.jet(cam)[..., :3].astype(np.float32)
    overlay = np.clip(0.55 * base + 0.45 * heat, 0, 1)
    return Image.fromarray((overlay * 255).astype(np.uint8)), probs


st.set_page_config(page_title="Steel Surface Defect Detector", page_icon="🔍", layout="centered")
st.title("Steel Surface Defect Detector")
st.write(
    "Upload a grayscale image of a hot-rolled steel surface. A ResNet18 fine-tuned on NEU-CLS predicts one of "
    "6 defect classes, and the Grad-CAM heatmap shows which regions drove the prediction."
)
st.caption(
    "NEU-CLS is a small, relatively easy benchmark (about 99-100% test accuracy), so this is a portfolio demo, "
    "not a production inspection system. "
    "[Code and results on GitHub](https://github.com/abdulrehmanx9x-netizen/defect-detection-cnn)"
)

model = load_model()
upload = st.file_uploader("Steel surface image", type=["png", "jpg", "jpeg", "bmp"])
if upload is not None:
    image = Image.open(upload)
    overlay, probs = explain(model, image)
    top = int(np.argmax(probs))
    st.subheader(f"Prediction: {LABELS[top]} ({probs[top] * 100:.1f}% confidence)")
    c1, c2 = st.columns(2)
    c1.image(image.convert("L").resize((SIZE, SIZE)), caption="Input", use_container_width=True)
    c2.image(overlay, caption="Grad-CAM (where the model looked)", use_container_width=True)
    st.bar_chart({"probability": {LABELS[i]: float(p) for i, p in enumerate(probs)}})

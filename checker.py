"""Second model: EfficientNet-Lite0 features (Apache 2.0, trained on ImageNet) run with NumPy, plus a layer trained
for this project. It says whether a photo shows one of the six garments, another garment, or something else."""
from pathlib import Path
import numpy as np
from PIL import Image

M = None
def load():
    global M
    if M is None:
        M = {}
        for name in ("checker.npz", "people.npz"):                 # garment photos, photos of people
            with np.load(Path(__file__).parent / name) as z: M.update({k: z[k].astype(np.float32) if z[k].dtype == np.float16 else z[k] for k in z.files})
    return M

def prepare(im):
    im = im.convert("RGB"); w, h = im.size; s = 224 / max(w, h)
    a = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
    c = Image.new("RGB", (224, 224), (128, 128, 128)); c.paste(a, ((224 - a.width) // 2, (224 - a.height) // 2))
    return (np.asarray(c, np.float32) / 255 - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)

def conv(x, w, b, depthwise, stride):
    k = w.shape[2]
    if k == 1: return x @ w[:, :, 0, 0].T + b
    n = x.shape[0]; m = -(-n // stride); pad = max((m - 1) * stride + k - n, 0); lo = pad // 2
    x = np.pad(x, ((lo, pad - lo), (lo, pad - lo), (0, 0))); y = 0
    for i in range(k):
        for j in range(k):
            part = x[i:i + (m - 1) * stride + 1:stride, j:j + (m - 1) * stride + 1:stride]
            y = y + (part * w[:, 0, i, j] if depthwise else part @ w[:, :, i, j].T)
    return y + b

def features(im):
    """7 x 7 map of 1280 features; its mean is what the layers below use."""
    m = load(); x = prepare(im); keep = []
    for i, (depthwise, stride, act, skip) in enumerate(m["ops"]):
        keep.append(x); x = conv(x, m[f"w{i}"], m[f"b{i}"], depthwise, stride)
        if act: x = np.clip(x, 0, 6)
        if skip: x = x + keep[i + 1 - skip]
    return x

def kinds(f):
    """Log probabilities of the 12 kinds."""
    m = load(); s = m["hw"] @ ((f - m["hm"]) / m["hs"]) + m["hb"]
    return s - s.max() - np.log(np.exp(s - s.max()).sum())

def familiar(f):
    """True when the photo looks like the photos of this project."""
    m = load(); return float(m["dw"][0] @ ((f - m["dm"]) / m["ds"]) + m["db"][0]) > 0

def imagenet(f):
    m = load(); s = m["iw"] @ f + m["ib"]; p = np.exp(s - s.max()); return p / p.sum()

CHEST = [0, 1, 3, 5, 6]                       # Funaanad, Jaakad, Shaati, Suut, dress
def chest(f, neck=False):
    """Log probabilities of the five kinds in CHEST for the upper body, or only the neck area, of a person."""
    m = load(); a = "n" if neck else "c"; s = m[a + "w"] @ ((f - m[a + "m"]) / m[a + "s"]) + m[a + "b"]
    return s - s.max() - np.log(np.exp(s - s.max()).sum())

def where(im, k, person=False):
    """Class activation map: how much each part of the photo speaks for class k against the others, 0 to 1."""
    m = load(); W, mean, scale = (m["cw"], m["cm"], m["cs"]) if person else (m["hw"][:6], m["hm"], m["hs"]); k = CHEST.index(k) if person else k
    w = W[k] - np.delete(W, k, 0).mean(0); a = np.clip(features(im) @ (w / scale) - w @ (mean / scale), 0, None)
    a = a / (a.max() + 1e-9); big = np.asarray(Image.fromarray((a * 255).astype(np.uint8)).resize((224, 224), Image.BICUBIC))
    s = 224 / max(im.size); w, h = max(1, round(im.width * s)), max(1, round(im.height * s)); x, y = (224 - w) // 2, (224 - h) // 2
    return np.asarray(Image.fromarray(big[y:y + h, x:x + w]).resize(im.size, Image.BILINEAR)) / 255.

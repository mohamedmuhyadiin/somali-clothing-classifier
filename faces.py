"""Finds visible faces (MTCNN, weights from facenet-pytorch, MIT licence) with NumPy. It gives positions only and never says who a person is."""
from pathlib import Path
import numpy as np
from PIL import Image

W = None
def conv(x, net, k):
    w, b = W[f"{net}.{k}.weight"], W[f"{net}.{k}.bias"]; o, c, h, v = w.shape; n, H, Wd, _ = x.shape; y = 0
    for i in range(h):
        for j in range(v): y = y + x[:, i:H - h + 1 + i, j:Wd - v + 1 + j] @ w[:, :, i, j].T
    return y + b

def prelu(x, net, k): return np.where(x > 0, x, x * W[f"{net}.prelu{k}.weight"])
def dense(x, net, k): return x @ W[f"{net}.{k}.weight"].T + W[f"{net}.{k}.bias"]
def pool(x, k):
    n, h, w, c = x.shape; o = lambda s: -(-(s - k) // 2) + 1; H, V = o(h), o(w)
    x = np.pad(x, ((0, 0), (0, (H - 1) * 2 + k - h), (0, (V - 1) * 2 + k - w), (0, 0)), constant_values=-1e9)
    return np.max([x[:, i:i + (H - 1) * 2 + 1:2, j:j + (V - 1) * 2 + 1:2] for i in range(k) for j in range(k)], 0)
def yes(x): x = x - x.max(-1, keepdims=True); e = np.exp(x); return (e / e.sum(-1, keepdims=True))[..., 1]

def pnet(x):
    x = pool(prelu(conv(x, "p", "conv1"), "p", 1), 2); x = prelu(conv(x, "p", "conv2"), "p", 2); x = prelu(conv(x, "p", "conv3"), "p", 3)
    return conv(x, "p", "conv4_2")[0], yes(conv(x, "p", "conv4_1"))[0]
def rnet(x):
    x = pool(prelu(conv(x, "r", "conv1"), "r", 1), 3); x = pool(prelu(conv(x, "r", "conv2"), "r", 2), 3); x = prelu(conv(x, "r", "conv3"), "r", 3)
    x = prelu(dense(x.transpose(0, 2, 1, 3).reshape(len(x), -1), "r", "dense4"), "r", 4); return dense(x, "r", "dense5_2"), yes(dense(x, "r", "dense5_1"))
def onet(x):
    x = pool(prelu(conv(x, "o", "conv1"), "o", 1), 3); x = pool(prelu(conv(x, "o", "conv2"), "o", 2), 3); x = pool(prelu(conv(x, "o", "conv3"), "o", 3), 2); x = prelu(conv(x, "o", "conv4"), "o", 4)
    x = prelu(dense(x.transpose(0, 2, 1, 3).reshape(len(x), -1), "o", "dense5"), "o", 5); return dense(x, "o", "dense6_2"), yes(dense(x, "o", "dense6_1"))

def nms(b, s, t, small=False):
    keep, order = [], np.argsort(-s); area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    while len(order):
        i, r = order[0], order[1:]; keep.append(i)
        w = np.clip(np.minimum(b[i, 2], b[r, 2]) - np.maximum(b[i, 0], b[r, 0]), 0, None) * np.clip(np.minimum(b[i, 3], b[r, 3]) - np.maximum(b[i, 1], b[r, 1]), 0, None)
        order = r[w / (np.minimum(area[i], area[r]) if small else area[i] + area[r] - w + 1e-9) <= t]
    return np.array(keep, int)

def move(b, d): s = np.c_[b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]] + 1; return b + d * np.c_[s, s]
def square(b):
    m = np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1])[:, None]; c = (b[:, :2] + b[:, 2:]) / 2; return np.c_[c - m / 2, c + m / 2]
def cut(im, b, n): return np.stack([(np.asarray(im.crop([round(v) for v in q]).resize((n, n), Image.BOX if q[2] - q[0] > n else Image.BILINEAR), np.float32) - 127.5) / 128 for q in b])

def find(im):
    """List of (left, top, right, bottom, score), biggest first."""
    global W
    if W is None:
        with np.load(Path(__file__).parent / "faces.npz") as z: W = {k: z[k] * z[k + "|s"] if k + "|s" in z.files else z[k] for k in z.files if "|" not in k}
    k = min(1, 640 / max(im.size)); im = im.convert("RGB").resize((max(24, round(im.width * k)), max(24, round(im.height * k)))); B, S = [], []
    s = 12 / 24
    while min(im.size) * s >= 12:
        a = np.asarray(im.resize((int(im.width * s + 1), int(im.height * s + 1)), Image.BOX if s < 1 else Image.BILINEAR), np.float32)
        d, p = pnet(((a - 127.5) / 128)[None]); y, x = np.where(p >= .6)
        if len(y):
            b = np.c_[(x * 2 + 1) / s, (y * 2 + 1) / s, (x * 2 + 12) / s, (y * 2 + 12) / s]; i = nms(b, p[y, x], .5); w = 11 / s; B.append((b + d[y, x] * w)[i]); S.append(p[y, x][i])
        s *= .709
    if not B: return []
    b, s = np.concatenate(B), np.concatenate(S); i = nms(b, s, .7); b = square(b[i][:300])
    d, s = rnet(cut(im, b, 24)); i = s > .7; b, s, d = b[i], s[i], d[i]
    if not len(b): return []
    i = nms(b, s, .7); b = square(move(b[i], d[i])); d, s = onet(cut(im, b, 48)); i = s > .9; b, s, d = b[i], s[i], d[i]
    if not len(b): return []
    b = move(b, d); i = nms(b, s, .5, True); return sorted([tuple(v / k for v in b[j]) + (float(s[j]),) for j in i], key=lambda f: f[0] - f[2])

"""Does a person wear anything on the upper body? Compares the chest with the skin of the same person's face (NumPy only)."""
from pathlib import Path
import numpy as np
from PIL import Image

M = None
def _numbers(a, ref):
    """Colour difference from the face, brightness and roughness of one 16 x 16 patch."""
    a = a.astype(float) + 4; q = a.reshape(-1, 3); m = np.median(q, 0); share = lambda v: v[:2] / v.sum()
    c = q[:, :2] / q.sum(1, keepdims=True); d = share(m) - share(ref); light = np.log(m.sum() / ref.sum()); g = np.log(a.sum(2))
    rough = np.log(.003 + (abs(np.diff(g, axis=0)).mean() + abs(np.diff(g, axis=1)).mean()) / 2)
    return [abs(d[0]), abs(d[1]), d[0] + d[1], light, abs(light), rough, c.std(0).mean(), (np.hypot(*(c - share(ref)).T) < .035).mean()]

def bare(im, face):
    """Probability that the chest below this face is bare skin. The weights were fitted on Clothing Co-Parsing."""
    global M
    if M is None:
        with np.load(Path(__file__).parent / "skin.npz") as z: M = {k: z[k] for k in z.files}
    l, t, r, b = face[:4]; w, h, c = r - l, b - t, (l + r) / 2
    ref = np.median(np.asarray(im.crop((int(l + .2 * w), int(t + .35 * h), int(r - .2 * w), int(b - .12 * h))).resize((24, 24), Image.BOX)).reshape(-1, 3).astype(float) + 4, 0)
    spots = [(x, y) for y in (.75, 1.3) for x in (-.55, 0, .55)] if b + 1.05 * h <= im.height else [(-.55, .45), (.55, .45)]
    boxes = [(int(c + (x - .25) * h), int(b + (y - .25) * h), int(c + (x + .25) * h), int(b + (y + .25) * h)) for x, y in spots]
    boxes = [q for q in boxes if q[0] >= 0 and q[2] <= im.width and q[3] <= im.height]
    if len(boxes) < 2: return 0.
    x = (np.array([_numbers(np.asarray(im.crop(q).resize((16, 16), Image.BOX)), ref) for q in boxes]) - M["mean"]) / M["scale"]
    i, j = np.triu_indices(x.shape[1]); z = np.c_[np.ones(len(x)), x, x[:, i] * x[:, j]] @ M["w"] + M["b"]; return float((1 / (1 + np.exp(-z))).mean())

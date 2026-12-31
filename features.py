"""Feature extraction shared by the notebook (Task 4) and the deployed app (Task 9)."""
import numpy as np
try: import cv2
except ImportError: import cv2_lite as cv2
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops, hog

SIZE = 128

def letterbox(im, size=SIZE):
    """Resize a PIL image keeping its aspect ratio and pad to a square with the median border colour."""
    im = im.convert("RGB"); w, h = im.size; s = size / max(w, h)
    a = np.asarray(im.resize((max(1, round(w*s)), max(1, round(h*s)))))
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    out = np.empty((size, size, 3), np.uint8); out[:] = np.median(border, axis=0)
    y, x = (size - a.shape[0])//2, (size - a.shape[1])//2
    out[y:y+a.shape[0], x:x+a.shape[1]] = a
    return out

def f_hsv(a):
    h = cv2.cvtColor(a, cv2.COLOR_RGB2HSV)
    parts = [np.histogram(h[..., c], b, (0, r))[0] for c, b, r in ((0, 16, 180), (1, 8, 256), (2, 8, 256))]
    v = np.concatenate(parts) / h[..., 0].size
    return v, [f"hsv_{c}{i}" for c, b in (("h", 16), ("s", 8), ("v", 8)) for i in range(b)]

def f_moments(a):
    x = a.reshape(-1, 3) / 255.; m, s = x.mean(0), x.std(0) + 1e-6
    sk = (((x - m) / s) ** 3).mean(0)
    return np.r_[m, s, sk], [f"mom_{k}_{c}" for k in ("mean", "std", "skew") for c in "RGB"]

def f_texture(a):
    g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    l = np.histogram(local_binary_pattern(g, 8, 1, "uniform"), 10, (0, 10), density=True)[0]
    gm = graycomatrix(g // 8, [1, 4], [0, np.pi/2], levels=32, symmetric=True, normed=True)
    props = ("contrast", "homogeneity", "energy", "correlation")
    return np.r_[l, [graycoprops(gm, p).mean() for p in props]], [f"tex_lbp{i}" for i in range(10)] + [f"tex_glcm_{p}" for p in props]

def f_hog(a):
    v = hog(cv2.resize(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), (96, 96)), 9, (16, 16), (2, 2))
    return v, [f"hog_{i}" for i in range(len(v))]

def f_domain(a):
    """Clothing-specific measurements."""
    n = a.shape[0]; lab = cv2.cvtColor(a, cv2.COLOR_RGB2LAB).astype(float)
    g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(float)
    r = lambda y0, y1, x0, x1: lab[int(y0*n):int(y1*n), int(x0*n):int(x1*n)].reshape(-1, 3).mean(0)
    bg = np.r_[lab[:6].reshape(-1, 3), lab[:, :6].reshape(-1, 3), lab[:, -6:].reshape(-1, 3)].mean(0)
    centre_bg = np.linalg.norm(r(.35, .65, .4, .6) - bg)
    mid = r(.68, .9, .46, .54); leg = (r(.68, .9, .33, .42) + r(.68, .9, .58, .67)) / 2
    leg_gap = np.linalg.norm(mid - leg)                       # background visible between two legs
    gx = np.abs(cv2.Sobel(g, cv2.CV_64F, 1, 0))
    placket = gx[int(.3*n):int(.7*n), int(.44*n):int(.56*n)].mean() / (gx.mean() + 1e-6)   # zip / button line
    collar = g[int(.12*n):int(.35*n), int(.38*n):int(.62*n)].std()                          # collar, lapel, tie
    symmetry = np.nan_to_num(np.corrcoef(g.ravel(), g[:, ::-1].ravel())[0, 1])
    sleeve = np.linalg.norm((r(.55, .7, .12, .25) + r(.55, .7, .75, .88)) / 2 - bg)         # long sleeves reach here
    return np.array([centre_bg, leg_gap, placket, collar, symmetry, sleeve]), ["dom_centre_bg", "dom_leg_gap", "dom_placket", "dom_collar", "dom_symmetry", "dom_sleeve"]

GROUPS = {"HSV histogram": f_hsv, "Colour moments": f_moments, "Texture (LBP+GLCM)": f_texture, "HOG": f_hog, "Domain-specific": f_domain}

def extract(a):
    """a: uint8 RGB array from letterbox(). Returns (vector, names, groups)."""
    V, N, G = [], [], []
    for k, f in GROUPS.items():
        v, n = f(a); V.append(v); N += n; G += [k]*len(n)
    return np.concatenate(V).astype(np.float32), N, G

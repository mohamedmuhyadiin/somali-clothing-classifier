"""The few OpenCV functions this app needs, written with NumPy. Used only when OpenCV is not installed."""
import numpy as np
COLOR_RGB2HSV, COLOR_RGB2GRAY, COLOR_RGB2LAB, CV_64F = "hsv", "gray", "lab", None

def cvtColor(a, code):
    a = np.asarray(a); r, g, b = (a[..., i].astype(np.int64) for i in range(3))
    if code == "gray": return ((4899 * r + 9617 * g + 1868 * b + 8192) >> 14).astype(np.uint8)
    if code == "hsv":
        v = np.maximum(np.maximum(r, g), b); d = v - np.minimum(np.minimum(r, g), b); n = np.maximum(d, 1).astype(float)
        h = np.where(v == r, (g - b) / n, np.where(v == g, 2 + (b - r) / n, 4 + (r - g) / n)) * 30
        h = np.floor(np.where(d == 0, 0, np.where(h < 0, h + 180, h)) + .5) % 180; s = np.floor(255 * d / np.maximum(v, 1) + .5)
        return np.stack([h, s, v], -1).astype(np.uint8)
    c = a / 255.; c = np.where(c > .04045, ((c + .055) / 1.055) ** 2.4, c / 12.92)
    xyz = c @ np.array([[.412453, .357580, .180423], [.212671, .715160, .072169], [.019334, .119193, .950227]]).T / np.array([.950456, 1, 1.088754])
    f = np.where(xyz > .008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116); y = xyz[..., 1]
    L = np.where(y > .008856, 116 * f[..., 1] - 16, 903.3 * y) * 255 / 100
    return np.clip(np.stack([L, 500 * (f[..., 0] - f[..., 1]) + 128, 200 * (f[..., 1] - f[..., 2]) + 128], -1) + .5, 0, 255).astype(np.uint8)

def resize(a, size):
    """Bilinear, pixel centres aligned as in OpenCV. Grey images only."""
    def axis(n, m):
        p = (np.arange(m) + .5) * n / m - .5; i = np.floor(p).astype(int); return np.clip(i, 0, n - 1), np.clip(i + 1, 0, n - 1), p - i
    y0, y1, fy = axis(a.shape[0], size[1]); x0, x1, fx = axis(a.shape[1], size[0]); a = a.astype(float); fy = fy[:, None]
    return np.floor((a[y0][:, x0] * (1 - fx) + a[y0][:, x1] * fx) * (1 - fy) + (a[y1][:, x0] * (1 - fx) + a[y1][:, x1] * fx) * fy + .5).astype(np.uint8)

def Sobel(g, depth, dx, dy):
    """Horizontal 3 x 3 Sobel."""
    p = np.pad(g, 1, mode="reflect"); d = p[:, 2:] - p[:, :-2]
    return d[:-2] + 2 * d[1:-1] + d[2:]

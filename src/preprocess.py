"""Turn a drawn or photographed letter into a 28x28 EMNIST-style input.

EMNIST letters are white ink on black, cropped to the letter and centred,
with the letter's long side filling most of the frame. We do the same.
"""
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage


def keep_letter(g):
    """Drop specks and border shadows in a photo: keep the main ink blobs only."""
    lab, n = ndimage.label(g > 0.2)
    if n <= 1:
        return g
    sizes = ndimage.sum(np.ones_like(g), lab, index=range(1, n + 1))
    h, w = g.shape
    edge = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    biggest = int(np.argmax(sizes)) + 1
    keep = [k for k in range(1, n + 1)
            if k == biggest or (sizes[k - 1] >= 0.03 * sizes[biggest - 1] and k not in edge)]
    # if the biggest blob is a border shadow, prefer the biggest blob away from the border
    if biggest in edge:
        inner = [k for k in range(1, n + 1) if k not in edge]
        if inner and sizes[max(inner, key=lambda k: sizes[k - 1]) - 1] >= 0.002 * h * w:
            b = max(inner, key=lambda k: sizes[k - 1])
            keep = [k for k in inner if sizes[k - 1] >= 0.03 * sizes[b - 1]]
    mask = np.isin(lab, keep)
    mask = ndimage.binary_dilation(mask, iterations=2)
    return np.where(mask, g, 0)


def preprocess(img: Image.Image, is_photo: bool):
    """Return a float32 (28, 28) array in [0, 1], or None if no letter is found."""
    img = ImageOps.exif_transpose(img)     # phone photos: apply the camera's rotation
    if img.mode in ('RGBA', 'LA', 'P'):
        img = img.convert('RGBA')
        bg = Image.new('RGBA', img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    img.thumbnail((400, 400))
    g = np.asarray(img.convert('L'), dtype=np.float32) / 255

    if is_photo:
        if g.mean() > 0.5:          # dark ink on light paper -> invert to white ink on black
            g = 1 - g
        bg, hi = np.percentile(g, 50), np.percentile(g, 99.5)
        if hi - bg < 0.08:          # no contrast, so no letter
            return None
        g = np.clip((g - bg) / (hi - bg), 0, 1)
        g[g < 0.12] = 0             # remove paper texture / noise
        g = keep_letter(g)

    ys, xs = np.where(g > 0.2)
    if len(xs) == 0:
        return None
    crop = g[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    # square frame; the letter's long side takes 24 of the 28 pixels, centred
    h, w = crop.shape
    side = max(8, int(np.ceil(max(h, w) * 28 / 24)))
    canvas = np.zeros((side, side), np.float32)
    y0, x0 = (side - h) // 2, (side - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = crop

    small = Image.fromarray((canvas * 255).astype(np.uint8)).resize((28, 28), Image.LANCZOS)
    out = np.asarray(small, dtype=np.float32) / 255
    return out / max(float(out.max()), 1e-3)

"""Crop the white margin around the REV11 cut-out photo: media/<any image> -> media/rev11.png (then rebuild)."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

MEDIA = Path(__file__).resolve().parent / "media"
src = next((f for f in sorted(MEDIA.iterdir()) if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")
            and f.name != "rev11.png"), None) if len(sys.argv) < 2 else Path(sys.argv[1])
if src is None:
    sys.exit("no photo in poster/media/")
im = Image.open(src).convert("RGB")
a = np.asarray(im).astype(int)
ink = (255 * 3 - a.sum(2)) > 40                      # anything visibly darker than white
rows, cols = np.flatnonzero(ink.mean(1) > 0.02), np.flatnonzero(ink.mean(0) > 0.02)
pad = int(0.02 * max(im.size))
box = (max(cols[0] - pad, 0), max(rows[0] - pad, 0), min(cols[-1] + pad, im.width), min(rows[-1] + pad, im.height))
im.crop(box).save(MEDIA / "rev11.png")
print(f"{src.name}: {im.size} -> cropped {box}")

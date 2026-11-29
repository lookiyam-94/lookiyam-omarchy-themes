"""Pull Graphite's wallpapers back to neutral graphite.

The wallpapers came out blue-black (shadows at about 0.45 saturation, hue
200-225), while the UI greys in colors.toml have no hue at all. This keeps
the blue only in the light sources and turns everything darker into near
neutral grey, then lifts the black floor slightly toward the UI backgrounds.

Chroma is scaled by luminance: below LO almost all of it goes (SHADOW_KEEP
remains, for a faint cool cast), above HI it is untouched, smoothstep in
between. Faint zero-mean grain hides banding in the flattened gradients.

Run from the repository root:
    uv run --with numpy --with pillow python tools/gen_graphite_neutral.py [SRC_DIR] [OUT_DIR]
Defaults to rewriting themes/graphite/backgrounds in place.
"""

from pathlib import Path
import sys

import numpy as np
from PIL import Image

LO, HI = 0.10, 0.42      # luma range over which colour returns
SHADOW_KEEP = 0.18       # share of chroma kept in the shadows
FLOOR = 0.035            # black lifts to about #090909
GRAIN = 0.6 / 255        # zero-mean noise amplitude

SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("themes/graphite/backgrounds")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else SRC


def neutralise(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    luma = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    t = np.clip((luma - LO) / (HI - LO), 0, 1)
    keep = SHADOW_KEEP + (1 - SHADOW_KEEP) * (t * t * (3 - 2 * t))
    out = luma[..., None] + (rgb - luma[..., None]) * keep[..., None]
    out = FLOOR + out * (1 - FLOOR)
    out += rng.uniform(-GRAIN, GRAIN, out.shape[:2]).astype(np.float32)[..., None]
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    for path in sorted(SRC.glob("*.png")):
        rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255
        out = neutralise(rgb, rng)
        img = Image.fromarray((np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8), "RGB")
        img.save(OUT / path.name, optimize=True)
        print(path.name)


if __name__ == "__main__":
    main()

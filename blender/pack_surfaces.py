"""Build the WebGL surface maps with Pillow (WebP support required)."""
from pathlib import Path
from math import exp
from PIL import Image, ImageEnhance

root = Path(__file__).resolve().parents[1]
source = root / "artifacts/materials"
dest = root / "public/surfaces"


def layer(name, size, component=None):
    with Image.open(source / (name + ".jpg")) as image:
        data = image.getchannel(component) if component else image.convert("L")
        return data.resize((size, size), Image.Resampling.LANCZOS)


def save(name, image, quality=88):
    image.save(dest / (name + ".webp"), quality=quality, method=6)


def oak(size):
    with Image.open(source / "oak_veneer_02_Diffuse.jpg") as image:
        wood = image.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    # Sigmoid contrast, with the same 70% midpoint as the original finish.
    def curve(x):
        return 1 / (1 + exp(6 * (.7 - x)))
    lut = [round(255 * (curve(x / 255) - curve(0)) / (curve(1) - curve(0))) for x in range(256)]
    wood = ImageEnhance.Color(wood.point(lut * 3)).enhance(.85)
    save(f"oak-{size}", ImageEnhance.Brightness(wood).enhance(.94))

    # Normalize before reducing to 8 bits. The 1K JPG has only seven levels.
    with Image.open(source / "oak_veneer_02_Displacement.png") as image:
        height = image.convert("F")
        lo, hi = height.getextrema()
        if hi <= lo or hi <= 255:
            raise ValueError("Expected a 16-bit non-flat oak height map")
        height = height.point(lambda v: (v - lo) * (255 / (hi - lo)))
        height = height.resize((size, size), Image.Resampling.LANCZOS).convert("L")
    arm = "oak_veneer_02_arm"
    save(f"oak-detail-{size}", Image.merge("RGB", (
        height, layer(arm, size, "G"), layer(arm, size, "R"))), 88)


if __name__ == "__main__":
    dest.mkdir(parents=True, exist_ok=True)
    for size in (512, 1024):
        oak(size)
    save("rug", Image.merge("RGB", (
        layer("wool_boucle_Displacement", 256),
        layer("wool_boucle_arm", 256, "G"),
        layer("wool_boucle_Diffuse", 256))))
    save("cloth", Image.merge("RGB", (
        layer("cotton_jersey_Diffuse", 256),
        layer("poly_wool_herringbone_Diffuse", 256),
        layer("poly_wool_herringbone_nor_gl", 256, "G"))))

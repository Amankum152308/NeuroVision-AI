from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

DATA = Path(__file__).resolve().parents[2] / "data"
SOURCE = DATA / "exploratory_tv_reconstruction.npz"
OUT = DATA / "visual_qc"

OUT.mkdir(parents=True, exist_ok=True)

data = np.load(SOURCE)
volume = data["volume"]
mask = data["mask"]

if volume.shape != mask.shape:
    raise RuntimeError("MRI and mask shapes do not match.")

annotated_slices = np.where(mask.reshape(mask.shape[0], -1).any(axis=1))[0]

if len(annotated_slices) == 0:
    raise RuntimeError("No annotated slices found.")

tiles = []

for index in annotated_slices:
    mri = volume[index]
    current_mask = mask[index].astype(bool)

    low, high = np.percentile(mri, [1, 99])

    if high <= low:
        raise RuntimeError(f"Invalid intensity range on slice {index}.")

    gray = np.clip((mri - low) / (high - low), 0, 1)
    gray = (gray * 255).astype(np.uint8)

    rgb = np.stack([gray, gray, gray], axis=-1)

    # Red overlay, blended only inside the TV mask.
    rgb[current_mask] = (
        0.45 * rgb[current_mask]
        + 0.55 * np.array([255, 0, 0])
    ).astype(np.uint8)

    image = Image.fromarray(rgb, mode="RGB")

    filename = OUT / f"slice_{index:03d}.png"
    image.save(filename)

    tile = Image.new("RGB", (420, 440), (25, 25, 25))
    tile_image = image.resize((384, 384))
    tile.paste(tile_image, (18, 35))

    draw = ImageDraw.Draw(tile)
    draw.text((18, 10), f"Slice {index} | Mask pixels: {int(current_mask.sum())}", fill="white")

    tiles.append(tile)

columns = 4
rows = (len(tiles) + columns - 1) // columns

contact = Image.new(
    "RGB",
    (columns * 420, rows * 440),
    (15, 15, 15)
)

for i, tile in enumerate(tiles):
    x = (i % columns) * 420
    y = (i // columns) * 440
    contact.paste(tile, (x, y))

contact_path = OUT / "tv_overlay_contact_sheet.png"
contact.save(contact_path)

print("\nVISUAL QC IMAGES GENERATED")
print("Annotated slices:", len(annotated_slices))
print("Individual PNG files:", OUT)
print("Contact sheet:", contact_path)
print("MRI volume modified: No")
print("Mask modified: No")

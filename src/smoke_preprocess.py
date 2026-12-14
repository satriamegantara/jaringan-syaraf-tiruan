import ast
from pathlib import Path
from PIL import Image
import pandas as pd
import shutil

PROJECT_ROOT = Path('D:/VSCode/Jaringan Syaraf Tiruan')
DATASET_DIR = PROJECT_ROOT / 'data' / 'raw' / 'WaterMeters'
CSV_PATH = DATASET_DIR / 'data.csv'
OUT_DIR = PROJECT_ROOT / 'data' / 'processed' / 'digits' / 'annotated'
RESULTS_DIR = PROJECT_ROOT / 'results'
LABELS_CSV = PROJECT_ROOT / 'data' / 'processed' / 'digits' / 'annotated_labels.csv'

# If True, remove and recreate OUT_DIR before processing to ensure clean filenames
CLEAN_RECREATE = True

if CLEAN_RECREATE and OUT_DIR.exists():
    shutil.rmtree(OUT_DIR)
OUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = (64, 64)
# Set MAX_ROWS to None to process all rows
MAX_ROWS = None
PAD_FRAC = 0.02

print('CSV path:', CSV_PATH)
if not CSV_PATH.exists():
    raise SystemExit('data.csv not found at expected path')

df = pd.read_csv(CSV_PATH)
print('Rows in CSV:', len(df))

saved = []
labels = []
if MAX_ROWS is None:
    iterator = df.iterrows()
else:
    iterator = df.iloc[:MAX_ROWS].iterrows()

for i, row in iterator:
    photo = row['photo_name']
    value = row.get('value', '')
    loc = row.get('location', None)
    if pd.isna(loc):
        continue
    # parse location which may be a python-dict-like string
    parsed = None
    if isinstance(loc, str):
        try:
            parsed = ast.literal_eval(loc)
        except Exception:
            import json
            try:
                parsed = json.loads(loc.replace("'", '"'))
            except Exception:
                # skip malformed
                continue
    elif isinstance(loc, dict):
        parsed = loc
    else:
        continue

    if not parsed or parsed.get('type') != 'polygon':
        continue
    pts = parsed.get('data', [])
    if not pts:
        continue

    img_path = DATASET_DIR / 'images' / photo
    if not img_path.exists():
        # try top-level photo path
        img_path = DATASET_DIR / photo
        if not img_path.exists():
            # skip missing
            continue

    try:
        img = Image.open(img_path).convert('RGB')
    except Exception:
        continue
    w, h = img.size
    xs = [int(max(0, min(w-1, float(p['x']) * w))) for p in pts]
    ys = [int(max(0, min(h-1, float(p['y']) * h))) for p in pts]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    pad = int(PAD_FRAC * max(w, h))
    xmin = max(0, xmin - pad)
    ymin = max(0, ymin - pad)
    xmax = min(w, xmax + pad)
    ymax = min(h, ymax + pad)
    if xmax - xmin <= 4 or ymax - ymin <= 4:
        continue
    crop = img.crop((xmin, ymin, xmax, ymax)).resize(IMAGE_SIZE)
    stem = Path(photo).stem
    # create a cleaned numeric display for the value
    try:
        valf = float(value)
        val_display = format(valf, '.3f')
        safe_val = val_display.replace('.', '_')
    except Exception:
        val_display = str(value)
        safe_val = str(value).replace('.', '_')

    out_name = f"{stem}_val{safe_val}_{i}.png"
    out_path = OUT_DIR / out_name
    crop.save(out_path)
    saved.append(out_path)
    labels.append({'file': str(out_path.relative_to(PROJECT_ROOT)), 'value': val_display})

print('Crops saved:', len(saved))
if saved:
    print('Sample saved files:')
    for p in saved[:8]:
        print(' -', p)

# create a horizontal montage of up to 6 crops
from PIL import Image
n = min(6, len(saved))
if n > 0:
    imgs = [Image.open(p) for p in saved[:n]]
    w, h = imgs[0].size
    montage = Image.new('RGB', (w * n, h))
    for idx, im in enumerate(imgs):
        montage.paste(im, (idx * w, 0))
    preview = RESULTS_DIR / 'smoke_crops_preview.png'
    montage.save(preview)
    print('Saved montage preview to', preview)
else:
    print('No crops to preview')

# write labels CSV
if labels:
    df_labels = pd.DataFrame(labels)
    LABELS_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_labels.to_csv(LABELS_CSV, index=False)
    print('Wrote labels CSV to', LABELS_CSV)

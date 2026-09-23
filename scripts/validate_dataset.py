from pathlib import Path
import pandas as pd
import sys

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / 'data' / 'cyberbullying_demo_dataset'
CSV = DATASET / 'train.csv'
IMAGES = DATASET / 'images'

errors = []
if not CSV.exists(): errors.append(f'Missing CSV: {CSV}')
if not IMAGES.exists(): errors.append(f'Missing images folder: {IMAGES}')
if errors:
    print('Dataset validation FAILED')
    print('\n'.join(errors))
    print('\nExpected: data/cyberbullying_demo_dataset/train.csv and images/')
    sys.exit(1)

df = pd.read_csv(CSV)
required = {'id','image','text','label','label_name','split'}
missing = required - set(df.columns)
if missing: errors.append(f'Missing columns: {sorted(missing)}')
if not set(df['label'].dropna().unique()).issubset({0,1}): errors.append('label must contain only 0 or 1')
missing_images = [str(DATASET / p) for p in df['image'].astype(str) if not (DATASET / p).exists()]
if missing_images:
    errors.append(f'Missing image files: {len(missing_images)}')
    errors.extend(missing_images[:5])
if errors:
    print('Dataset validation FAILED\n' + '\n'.join(errors)); sys.exit(1)
print('Dataset validation PASSED')
print(f'CSV rows: {len(df)}')
print(f'Images found: {len(df)}')
print(f"Bully samples: {(df['label']==1).sum()}")
print(f"Non-bully samples: {(df['label']==0).sum()}")
print(df['split'].value_counts().to_string())

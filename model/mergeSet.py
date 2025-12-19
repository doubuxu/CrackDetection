# build_union_csv.py
import pandas as pd, os, tqdm, pathlib

sets = {
    'AEL_AIGLE_RN':'./aviliable/AEL_AIGLE_RN',
    'AEL_EASR':'./aviliable/AEL_EASR',
    'AEL_LCMS':'./aviliable/AEL_LCMS',
    'AsphaltCrack300':'./aviliable/AsphaltCrack300',
    'CFD':       './aviliable/CFD',
    'crack500':  './aviliable/crack500',
    'GAPS384':'./aviliable/GAPS384'
}

rows = []
for set_name, root in sets.items():
    img_dir   = pathlib.Path(root) / 'train'
    label_dir = pathlib.Path(root) / 'label'
    img_dir=img_dir.absolute().resolve()
    label_dir=label_dir.absolute().resolve()
    for img_p in tqdm.tqdm(img_dir.rglob('*'), desc=set_name):
        if img_p.suffix.lower() not in ['.jpg','.png']: continue
        # 先找同名掩码，再允许后缀不同
        stem = img_p.stem
        for ext in ['.png','.jpg','.jpeg']:
            lab_p = label_dir / (stem + ext)
            if lab_p.exists(): break
        else:   # 找不到就跳过
            continue
        rows.append({'set': set_name,
                     'img': str(img_p),
                     'label': str(lab_p)})

df = pd.DataFrame(rows)
df.to_csv('union.csv', index=False)
print(df.head(), '\nTotal:', len(df))
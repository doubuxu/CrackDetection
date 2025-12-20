# build_union_csv.py
import pandas as pd, os, tqdm, pathlib

sets = {
    'AEL_AIGLE_RN':'../dataset/aviliable/AEL_AIGLE_RN',
    'AEL_EASR':'../dataset/aviliable/AEL_EASR',
    'AEL_LCMS':'../dataset/aviliable/AEL_LCMS',
    'AsphaltCrack300':'../dataset/aviliable/AsphaltCrack300',
    'CFD':       '../dataset/aviliable/CFD',
    'crack500':  '../dataset/aviliable/crack500',
    'GAPS384':'../dataset/aviliable/GAPS384'
}

val_sets={
    'CFD':       '../dataset/aviliable/CFD',
    'crack500':  '../dataset/aviliable/crack500'  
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
df.to_csv('train.csv', index=False)
print(df.head(), '\nTotal:', len(df))

rows2=[]
for set_name, root in val_sets.items():
    img_dir   = pathlib.Path(root) / 'val'
    label_dir = pathlib.Path(root) / 'val_label'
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
        rows2.append({'set': set_name,
                     'img': str(img_p),
                     'label': str(lab_p)})

df = pd.DataFrame(rows2)
df.to_csv('val.csv', index=False)
print(df.head(), '\nTotal:', len(df))
"""Manifest-bound COCO import and immutable family-grouped research splits."""
import csv
import hashlib
import io
import json
import random
import zipfile
from datetime import date
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

DOMAINS=('adult_pret','kids_ethnic','wedding_formals')
NAMES=('other','kurta_kameez','bottom','dupatta')

def read_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))

def write_csv(path,rows,fields=None):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    fields=fields or list(dict.fromkeys(k for r in rows for k in r))
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    tmp.replace(path)

def write_json(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(obj,indent=2,sort_keys=True),encoding='utf-8'); tmp.replace(path)

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def freeze(path,obj):
    path=Path(path)
    obj=json.loads(json.dumps(obj,sort_keys=True))
    if path.exists() and json.loads(path.read_text(encoding='utf-8')) != obj:
        raise ValueError(f'Frozen protocol changed: {path}. Create a new experiment version; do not overwrite evidence.')
    write_json(path,obj)

def canonical_class(name):
    n=name.strip().lower().replace(' ','_').replace('-','_')
    aliases={'other':0,'background':0,'kurta_kameez':1,'kurta':1,'kameez':1,'shirt':1,'choli':1,
        'bottom':2,'trouser':2,'trousers':2,'shalwar':2,'lehenga':2,'skirt':2,'dupatta':3,'scarf':3,'shawl':3,'ignore':255}
    if n not in aliases: raise ValueError(f'Unknown semantic label: {name}. Correct class mapping explicitly.')
    return aliases[n]

def match_image(filename,rows):
    found=[r for r in rows if r['image_id'] in Path(filename).name]
    if len(found)!=1: raise ValueError(f'Expected one manifest identity for {filename}; found {len(found)}. No domain guessing allowed.')
    return found[0]

def rasterize(h,w,annotations,class_map):
    out=np.zeros((h,w),dtype=np.uint8)
    for cls in [2,1,3,255]:
        for ann in annotations:
            if ann['category_id'] not in class_map: raise ValueError('Unknown annotation category ID')
            if class_map[ann['category_id']]!=cls: continue
            seg=ann.get('segmentation')
            if isinstance(seg,list):
                canvas=Image.new('L',(w,h)); draw=ImageDraw.Draw(canvas)
                for poly in seg:
                    if len(poly)<6 or len(poly)%2: raise ValueError('Malformed COCO polygon')
                    draw.polygon(list(zip(poly[::2],poly[1::2])),fill=1)
                m=np.asarray(canvas)>0
            elif isinstance(seg,dict):
                from pycocotools import mask as mu
                rle=dict(seg)
                if isinstance(rle.get('counts'),str): rle['counts']=rle['counts'].encode()
                elif isinstance(rle.get('counts'),list): rle=mu.frPyObjects(rle,h,w)
                m=mu.decode(rle)
                if m.ndim==3: m=np.any(m,axis=2)
                if m.shape!=(h,w): raise ValueError('RLE dimensions differ from annotation image')
            else: raise ValueError('Missing/unsupported segmentation; bounding boxes are not semantic masks')
            out[np.asarray(m,dtype=bool)]=cls
    return out

def grouped_splits(rows,seed=42):
    groups=defaultdict(list)
    for r in rows: groups[r.get('family_id') or r['sku']].append(r)
    assigned={}
    for key,group in groups.items():
        prior={r['split'] for r in group if r.get('split') in {'train','val','test'}}
        if len(prior)>1: raise ValueError(f'Family {key} already crosses splits')
        if prior: assigned[key]=next(iter(prior))
    for domain in DOMAINS:
        keys=sorted(k for k,g in groups.items() if k not in assigned and any(r['domain']==domain for r in g))
        random.Random(seed).shuffle(keys)
        n=len(keys)
        for i,k in enumerate(keys): assigned[k]='test' if i<max(1,round(.15*n)) else ('val' if i<max(2,round(.30*n)) else 'train')
    out=[dict(r,split=assigned[r.get('family_id') or r['sku']]) for r in rows]
    fingerprints=defaultdict(set)
    for r in out:
        if r.get('source_sha256'): fingerprints[r['source_sha256']].add(r['split'])
    if any(len(s)>1 for s in fingerprints.values()): raise ValueError('Exact duplicate images cross splits; merge family IDs first')
    return out

def require_domains(rows):
    missing=set(DOMAINS)-{r['domain'] for r in rows}
    if missing: raise ValueError('Missing reviewed domains: '+', '.join(sorted(missing))+'; adult-only is not universal.')
    for domain in DOMAINS:
        subset=[r for r in rows if r['domain']==domain]
        if not subset: raise ValueError(f'Missing reviewed domain: {domain}; adult-only is not universal.')
        if any(r.get('review_status') not in {'human_reviewed','historical_gold'} for r in subset):
            raise ValueError(f'Unreviewed labels in {domain}')
        counts=Counter(r['split'] for r in subset)
        for s,minimum in [('train',5),('val',1),('test',1)]:
            if counts[s]<minimum: raise ValueError(f'{domain} needs >= {minimum} reviewed {s} images; found {counts[s]}')
    return True

def build_inventory(root,drive):
    adult=drive/'FashionFit_PK_FYP2_Research/01_PK_VTON_DATASET/pk_vton_manifest.csv'
    v3=drive/'FashionFit_PK_V3_Kids_Formal_Extension/01_KIDS_AND_FORMAL_DATA/v3_kids_formal_manifest.csv'
    rows=[]
    for path,default in [(adult,'adult_pret'),(v3,None)]:
        for r in read_csv(path):
            ip=Path(r['path'])
            if not ip.is_file(): raise FileNotFoundError(f'Source image unavailable: {ip}')
            domain=r.get('domain') or default
            if domain not in DOMAINS: raise ValueError(f'Unknown domain: {domain}')
            rows.append(dict(image_id=r['image_id'],domain=domain,sku=r['sku'],family_id=r['sku'],
                image_path=str(ip),source_sha256=sha(ip),brand=r.get('brand',''),source_use_status='existing_catalog_research_source'))
    # Preserve the exact historical adult Gold split, including all sibling views.
    from sklearn.model_selection import train_test_split
    gold=read_csv(drive/'FashionFit_PK_FYP2_Research/01_PK_VTON_DATASET/gold_4class_masks/gold_4class_index.csv')
    train,temp=train_test_split(gold,test_size=.30,random_state=42,stratify=[r['has_dupatta'] for r in gold])
    val,test=train_test_split(temp,test_size=.50,random_state=42,stratify=[r['has_dupatta'] for r in temp])
    for split,part in [('train',train),('val',val),('test',test)]:
        ids={match_image(g['image_id'],rows)['image_id'] for g in part}
        families={r['family_id'] for r in rows if r['image_id'] in ids}
        for r in rows:
            if r['family_id'] in families: r['split']=split
    rows=grouped_splits(rows)
    freeze(root/'03_METADATA/inventory_lock.json',rows)
    write_csv(root/'03_METADATA/inventory.csv',rows)
    existing=drive/'FashionFit_PK_V3_Kids_Formal_Extension/01_KIDS_AND_FORMAL_DATA/roboflow_v3_manifest.csv'
    if existing.is_file():
        ids={r['image_id'] for r in read_csv(existing)}
        selected=[r for r in rows if r['image_id'] in ids]
        if len(selected)!=len(ids): raise ValueError('Existing Roboflow plan does not match the image inventory')
    else:
        selected=[]
        for domain in ('kids_ethnic','wedding_formals'):
            unique={}
            for r in rows:
                if r['domain']==domain: unique.setdefault(r['family_id'],r)
            keys=sorted(unique); random.Random(42).shuffle(keys)
            selected.extend(unique[k] for k in keys[:50])
    write_csv(root/'04_ANNOTATION/annotation_plan.csv',selected)
    write_csv(root/'04_ANNOTATION/reviewed_images_TEMPLATE.csv',
        [dict(image_id=r['image_id'],reviewer_id='',reviewed_at='',review_status='pending',notes='') for r in selected])
    write_csv(root/'04_ANNOTATION/garment_attributes_TEMPLATE.csv',
        [dict(image_id=r['image_id'],domain=r['domain'],garment_type='unknown',single_person='unknown',notes='') for r in selected])
    if not existing.is_file():
        zpath=root/'04_ANNOTATION/NEW_PACKET_50_KIDS_50_FORMALS.zip'; zpath.parent.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED) as z:
            for r in selected:
                ext=Path(r['image_path']).suffix.lower()
                z.write(r['image_path'],r['image_id']+ext)
    print('Inventory:',dict(Counter(r['domain'] for r in rows)))
    print('New packet is optional: reuse the existing Roboflow project rather than importing duplicate images.')
    return rows

def import_coco(root,zip_path,inventory,reviews,historical=False):
    out=[]; review_map={r['image_id']:r for r in reviews}
    with zipfile.ZipFile(zip_path) as z:
        for name in sorted(z.namelist()):
            if not name.endswith('_annotations.coco.json'): continue
            coco=json.loads(z.read(name)); by_img=defaultdict(list)
            for a in coco['annotations']: by_img[a['image_id']].append(a)
            used={a['category_id'] for a in coco['annotations']}
            cm={c['id']:canonical_class(c['name']) for c in coco['categories'] if c['id'] in used}
            parent=Path(name).parent
            for im in coco['images']:
                row=match_image(im['file_name'],inventory); iid=row['image_id']
                if historical and row['domain']!='adult_pret': raise ValueError('Historical adult import includes another domain')
                review=review_map.get(iid,{})
                if not historical and (review.get('review_status')!='human_reviewed' or not review.get('reviewer_id','').strip() or not review.get('reviewed_at','').strip()):
                    raise ValueError(f'Human review record missing for {iid}. Correct labels and complete reviewed_images.csv first.')
                if not historical: date.fromisoformat(review['reviewed_at'])
                image=Image.open(io.BytesIO(z.read(str(parent/im['file_name']).replace('\\','/')))).convert('RGB')
                w,h=image.size
                if (w,h)!=(int(im['width']),int(im['height'])): raise ValueError('COCO image dimensions mismatch')
                mask=rasterize(h,w,by_img[im['id']],cm)
                if not np.any(np.isin(mask,[1,2,3])): raise ValueError(f'Empty garment annotation: {iid}')
                ip=root/'02_DATA/reviewed_images'/f'{iid}.png'; mp=root/'02_DATA/reviewed_masks'/f'{iid}.png'
                ip.parent.mkdir(parents=True,exist_ok=True); mp.parent.mkdir(parents=True,exist_ok=True)
                image.save(ip); Image.fromarray(mask).save(mp)
                out.append(dict(row,image_path=str(ip),mask_path=str(mp),mask_sha256=sha(mp),
                    review_status='historical_gold' if historical else 'human_reviewed',
                    reviewer_id=review.get('reviewer_id',''),reviewed_at=review.get('reviewed_at',''),
                    has_dupatta=str(bool(np.any(mask==3)))))
    if len({r['image_id'] for r in out})!=len(out): raise ValueError('Duplicate/augmented images in COCO export; export originals only')
    return out

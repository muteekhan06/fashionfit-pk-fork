"""Progress logging must preserve real imports, masks and human-review refusals."""
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
import zipfile
from pathlib import Path
from PIL import Image

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from build_package import IMPORT_RUNNER
from fashionfit_v4.data import write_csv,read_csv

class ImportProgress(unittest.TestCase):
    def test_import_progress_preserves_masks_splits_and_review_gate(self):
        with tempfile.TemporaryDirectory() as td:
            drive=Path(td);root=drive/'study';inventory=[];reviews=[];images={};archives={'adult':[],'new':[]}
            for di,domain in enumerate(['adult_pret','kids_ethnic','wedding_formals']):
                for i in range(7):
                    iid=f'{domain}_{i:03}';b=io.BytesIO();Image.new('RGB',(8,8),(i,di*60,99)).save(b,format='PNG')
                    images[iid]=b.getvalue();raw=drive/(iid+'.png');raw.write_bytes(images[iid])
                    inventory.append(dict(image_id=iid,domain=domain,sku=iid,family_id=iid,image_path=str(raw),source_sha256=hashlib.sha256(images[iid]).hexdigest(),split='train' if i<5 else ('val' if i==5 else 'test')))
                    archives['adult' if di==0 else 'new'].append(iid)
                    if di:reviews.append(dict(image_id=iid,reviewer_id='TEST_FIXTURE_ONLY',reviewed_at='2026-11-27',review_status='human_reviewed'))
            write_csv(root/'03_METADATA/inventory.csv',inventory)
            write_csv(root/'04_ANNOTATION/reviewed_images.csv',reviews)
            adult=drive/'FashionFit_PK_FYP2_Research/01_PK_VTON_DATASET/gold_4class_masks/FashionFit-PK-4Class.coco-segmentation.zip'
            new=root/'04_ANNOTATION/incoming/V3_REVIEWED.coco.zip'
            for key,path in [('adult',adult),('new',new)]:
                path.parent.mkdir(parents=True,exist_ok=True)
                data=dict(images=[],annotations=[],categories=[dict(id=1,name='kurta_kameez')])
                with zipfile.ZipFile(path,'w') as z:
                    for j,iid in enumerate(archives[key]):
                        data['images'].append(dict(id=j,file_name=iid+'.png',width=8,height=8))
                        data['annotations'].append(dict(image_id=j,category_id=1,segmentation=[[1,1,6,1,6,6,1,6]]))
                        z.writestr('train/'+iid+'.png',images[iid])
                    z.writestr('train/_annotations.coco.json',json.dumps(data))
            runner=drive/'runner.py';runner.write_text(textwrap.dedent(IMPORT_RUNNER),encoding='utf-8')
            env=os.environ.copy();env['PYTHONPATH']=str(HERE)
            command=[sys.executable,'-u',str(runner),str(root),str(drive)]
            result=subprocess.run(command,env=env,capture_output=True,text=True,timeout=60)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            self.assertIn('[import 1/7]',result.stdout);self.assertIn('[import 14/14]',result.stdout)
            self.assertIn('[import] COMPLETE: 21 images',result.stdout)
            frozen=root/'05_SPLITS/frozen.csv';rows=read_csv(frozen);self.assertEqual(len(rows),21)
            for r in rows:
                self.assertEqual(r['mask_sha256'],hashlib.sha256(Path(r['mask_path']).read_bytes()).hexdigest())
                with Image.open(r['mask_path']) as mask:self.assertEqual(mask.getpixel((3,3)),1)
            prior=frozen.read_bytes();reviews[0]['review_status']='pending'
            write_csv(root/'04_ANNOTATION/reviewed_images.csv',reviews)
            rejected=subprocess.run(command,env=env,capture_output=True,text=True,timeout=60)
            self.assertNotEqual(rejected.returncode,0);self.assertIn('Human review record missing',rejected.stderr)
            self.assertNotIn('[import] COMPLETE:',rejected.stdout);self.assertEqual(frozen.read_bytes(),prior)

if __name__=='__main__':unittest.main()

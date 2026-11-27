import ast
import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fashionfit_v4.data import freeze,import_coco,write_csv,write_json,rasterize,grouped_splits

class EvidenceContracts(unittest.TestCase):
    def test_freeze_is_restartable_with_json_tuples(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'p.json'; original=dict(samples=[('image','hash')])
            freeze(p,original); freeze(p,original)

    def test_exact_duplicate_cannot_leak(self):
        rows=[dict(domain='adult_pret',sku='a',split='train',source_sha256='same'),dict(domain='adult_pret',sku='b',split='test',source_sha256='same')]
        with self.assertRaisesRegex(ValueError,'duplicate'): grouped_splits(rows)

    def test_coco_import_refuses_unreviewed_and_keeps_visible_classes(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); im=Image.new('RGB',(12,12),'green'); b=io.BytesIO(); im.save(b,format='PNG')
            data=dict(images=[dict(id=1,file_name='kid_001.png',width=12,height=12)],
                categories=[dict(id=2,name='bottom'),dict(id=3,name='dupatta')],
                annotations=[dict(image_id=1,category_id=2,segmentation=[[0,5,10,5,10,11,0,11]]),dict(image_id=1,category_id=3,segmentation=[[1,1,5,1,5,9,1,9]])])
            zp=root/'export.zip'
            with zipfile.ZipFile(zp,'w') as z:
                z.writestr('train/_annotations.coco.json',json.dumps(data));z.writestr('train/kid_001.png',b.getvalue())
            inv=[dict(image_id='kid_001',domain='kids_ethnic',sku='x',family_id='x',split='train')]
            with self.assertRaisesRegex(ValueError,'review'): import_coco(root,zp,inv,[])
            rows=import_coco(root,zp,inv,[dict(image_id='kid_001',review_status='human_reviewed',reviewer_id='actual_reviewer',reviewed_at='2026-11-26')])
            mask=np.asarray(Image.open(rows[0]['mask_path']))
            self.assertEqual(mask[6,2],3);self.assertEqual(mask[10,8],2);self.assertEqual(mask[0,11],0)

    def test_compressed_rle_decodes_exact_pixels(self):
        from pycocotools import mask as mu
        gt=np.zeros((12,9),dtype=np.uint8); gt[2:9,3:7]=1
        rle=mu.encode(np.asfortranarray(gt));rle['counts']=rle['counts'].decode()
        result=rasterize(12,9,[dict(category_id=9,segmentation=rle)],{9:3})
        np.testing.assert_array_equal(result,gt*3)

    def test_cases_require_verified_recipients_and_real_lehenga(self):
        from fashionfit_v4.vton import cases
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); rows=[]; attrs=[]
            for domain in ['adult_pret','kids_ethnic','wedding_formals']:
                for i in range(4):
                    iid=domain+str(i);rows.append(dict(image_id=iid,domain=domain,split='test',family_id=iid))
                    attrs.append(dict(image_id=iid,single_person='true',age_group='child' if domain=='kids_ethnic' else 'adult',garment_type='kurta_suit'))
            write_csv(root/'05_SPLITS/frozen.csv',rows)
            self.assertEqual(cases(root),[])
            self.assertIn('case_id',(root/'05_SPLITS/cases.csv').read_text())
            self.assertEqual(len(json.loads((root/'05_SPLITS/pending_scenarios.json').read_text())),6)
            write_csv(root/'04_ANNOTATION/garment_attributes.csv',attrs)
            plan=cases(root)
            self.assertNotIn('bridal_full',{r['scenario'] for r in plan})
            for r in attrs:
                if r['image_id'].startswith('wedding'):r['garment_type']='lehenga_choli'
            write_csv(root/'04_ANNOTATION/garment_attributes.csv',attrs)
            plan=cases(root)
            self.assertEqual(len(plan),24);self.assertEqual(len({r['scenario'] for r in plan}),6)
            attrs[0]['case_eligible']='false';write_csv(root/'04_ANNOTATION/garment_attributes.csv',attrs)
            plan=cases(root)
            self.assertFalse(any(attrs[0]['image_id'] in (r['source_image_id'],r['target_image_id']) for r in plan))
            attrs[0]['case_eligible']='true';write_csv(root/'04_ANNOTATION/garment_attributes.csv',attrs);cases(root)
            write_json(root/'10_RUNS/example/protocol.json',dict(started=True))
            attrs[0]['single_person']='false';write_csv(root/'04_ANNOTATION/garment_attributes.csv',attrs)
            with self.assertRaisesRegex(ValueError,'changed'):cases(root)

    def test_wilson_does_not_report_small_perfect_sample_as_certainty(self):
        from fashionfit_v4.reporting import wilson
        lo,hi=wilson(4,4);self.assertLess(lo,.6);self.assertAlmostEqual(hi,1)
        self.assertEqual(wilson(0,0),(None,None))

if __name__=='__main__':unittest.main()

import unittest
import tempfile
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

class Contracts(unittest.TestCase):
    def test_adult_only_cannot_be_universal(self):
        from fashionfit_v4.data import require_domains
        with self.assertRaisesRegex(ValueError,'kids_ethnic'):
            require_domains([dict(domain='adult_pret',split='train',review_status='human_reviewed')])

    def test_domain_comes_from_manifest_not_filename(self):
        from fashionfit_v4.data import match_image
        rows=[dict(image_id='v3_kid_abcdef',domain='kids_ethnic',sku='k1')]
        self.assertEqual(match_image('v3_kid_abcdef_jpg.rf.123.jpg',rows)['domain'],'kids_ethnic')
        with self.assertRaises(ValueError): match_image('unknown.jpg',rows)

    def test_shared_sku_never_crosses_splits(self):
        from fashionfit_v4.data import grouped_splits
        rows=[dict(image_id=f'{d}_{i}_{v}',domain=d,sku=f'{d}_{i}') for d in ['adult_pret','kids_ethnic','wedding_formals'] for i in range(12) for v in range(2)]
        out=grouped_splits(rows)
        for sku in {r['sku'] for r in out}:
            self.assertEqual(len({r['split'] for r in out if r['sku']==sku}),1)

    def test_unknown_label_is_not_silently_background(self):
        from fashionfit_v4.data import canonical_class
        with self.assertRaises(ValueError): canonical_class('unreviewed_lace')

    def test_ignore_padding_and_absent_class(self):
        from fashionfit_v4.metrics import confusion, summary
        gt=np.array([[0,1],[255,1]],dtype=np.uint8); pred=np.array([[0,1],[3,3]],dtype=np.uint8)
        result=summary(confusion(pred,gt))
        self.assertEqual(result['valid_pixels'],3)
        self.assertIsNone(result['per_class']['dupatta']['iou'])
        self.assertEqual(result['per_class']['dupatta']['false_positive_pixels'],1)

    def test_cross_age_changes_garment_not_person_age(self):
        from fashionfit_v4.protocol import scenario
        self.assertEqual(scenario('adult_pret','kids_ethnic','upper_body'),'adult_to_child')
        self.assertEqual(scenario('kids_ethnic','adult_pret','upper_body'),'child_to_adult')
        self.assertEqual(scenario('wedding_formals','adult_pret','flared_lehenga'),'bridal_full')

    def test_flared_mask_respects_explicit_protection(self):
        from fashionfit_v4.protocol import build_mask
        seg=np.zeros((50,40),dtype=np.uint8); seg[5:25,12:28]=1; seg[25:48,16:24]=2; seg[10:45,25:30]=3
        protected=np.zeros_like(seg); protected[30:35,10:14]=1
        m=build_mask(seg,'flared_lehenga',protected=protected)
        self.assertFalse(np.any(m[seg==3])); self.assertFalse(np.any(m[protected==1]))
        self.assertGreater(np.sum(m[46]),np.sum(seg[46]==2))

    def test_frozen_protocol_rejects_same_count_different_ids(self):
        from fashionfit_v4.data import freeze
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'lock.json'; freeze(p,[dict(image_id='a')])
            with self.assertRaises(ValueError): freeze(p,[dict(image_id='b')])

    def test_all_coco_rle_and_polygon_masks_preserve_classes(self):
        from fashionfit_v4.data import rasterize
        polygon=[1,1,4,1,4,4,1,4]
        m=rasterize(6,6,[dict(category_id=1,segmentation=[polygon])],{1:3})
        self.assertEqual(int(m[2,2]),3)

if __name__=='__main__': unittest.main()

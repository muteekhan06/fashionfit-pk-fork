"""CPU metadata/resume checks; all test images live in disposable directories."""
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fashionfit_v4.data import write_csv,write_json,sha
from run_reference_control import SELECTED,plan,reusable

class ReferenceControl(unittest.TestCase):
    def fixture(self,root):
        source=root/'s.png';target=root/'t.png';output=root/'out.png'
        for i,p in enumerate([source,target,output]):Image.new('RGB',(8,8),(30*i,50,80)).save(p)
        frozen=[dict(image_id='s',split='test',image_path=str(source)),dict(image_id='t',split='test',image_path=str(target))]
        write_csv(root/'05_SPLITS/frozen.csv',frozen)
        cases=[dict(case_id=c,mode='upper_body',scenario='TEST_ONLY',source_image_id='s',target_image_id='t') for c in SELECTED]
        rows=[dict(case_id=c,scenario='TEST_ONLY',source_image_id='s',target_image_id='t',status='succeeded',output_path=str(output),output_sha256=sha(output),reference_path=str(source)) for c in SELECTED]
        folder=root/'10_RUNS/benchmark_baseline_fashn_vton_1_5'
        write_csv(folder/'outputs.csv',rows)
        write_json(folder/'protocol.json',dict(model='fashn_vton_1_5',lora=None,cases=cases,author_code='TEST_PIN',checkpoint_revision='TEST_WEIGHT',seed=42,steps=30,guidance=1.5,inputs={'s':{'image':sha(source)},'t':{'image':sha(target)}}))
        return frozen,source,target,folder

    def test_prespecified_pairs_keep_original_model_settings(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);self.fixture(root);p=plan(root)
            self.assertEqual([c['case_id'] for c in p['selected_cases']],list(SELECTED))
            self.assertEqual(p['garment_photo_type'],'model');self.assertEqual(p['seed'],42)
            self.assertFalse((root/'10_RUNS/reference_strategy_fashn_modelphoto_v1/outputs.csv').exists())

    def test_changed_source_is_not_silently_reused(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);_,source,_,_=self.fixture(root);Image.new('RGB',(8,8),'red').save(source)
            with self.assertRaisesRegex(ValueError,'pixels changed'):plan(root)

    def test_train_subject_cannot_become_heldout_control(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);rows,*_=self.fixture(root);rows[0]['split']='train';write_csv(root/'05_SPLITS/frozen.csv',rows)
            with self.assertRaisesRegex(ValueError,'held-out'):plan(root)

    def test_resume_rejects_changed_output_bytes_or_protocol(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);p=root/'x.png';Image.new('RGB',(4,4),'red').save(p)
            meta=p.with_suffix('.json');record=dict(status='succeeded',protocol='abc',output_sha256=sha(p));write_json(meta,record)
            self.assertIsNotNone(reusable(p,meta,'abc'));self.assertIsNone(reusable(p,meta,'different'))
            Image.new('RGB',(4,4),'blue').save(p);self.assertIsNone(reusable(p,meta,'abc'))

if __name__=='__main__':unittest.main()

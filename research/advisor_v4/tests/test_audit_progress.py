"""Real subprocess audit over disposable tiny files; no model or Drive inference."""
import hashlib
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from PIL import Image

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from build_package import AUDIT_RUNNER
from fashionfit_v4.data import write_csv,read_csv

class AuditProgress(unittest.TestCase):
    def test_progress_keeps_real_inventory_hash_checks(self):
        with tempfile.TemporaryDirectory() as td:
            drive=Path(td);root=drive/'study';adult=[];v3=[];gold=[]
            for domain,count in [('adult_pret',20),('kids_ethnic',7),('wedding_formals',7)]:
                for i in range(count):
                    iid=f'{domain}_{i:03}';ip=drive/(iid+'.png')
                    Image.new('RGB',(4,4),(i,30+60*['adult_pret','kids_ethnic','wedding_formals'].index(domain),70)).save(ip)
                    row=dict(image_id=iid,sku=iid,domain=domain,path=str(ip),brand='TEST_ONLY')
                    (adult if domain=='adult_pret' else v3).append(row)
                    if domain=='adult_pret':gold.append(dict(image_id=iid,has_dupatta=str(bool(i%2))))
            ap=drive/'FashionFit_PK_FYP2_Research/01_PK_VTON_DATASET'
            vp=drive/'FashionFit_PK_V3_Kids_Formal_Extension/01_KIDS_AND_FORMAL_DATA'
            write_csv(ap/'pk_vton_manifest.csv',adult)
            write_csv(ap/'gold_4class_masks/gold_4class_index.csv',gold)
            write_csv(vp/'v3_kids_formal_manifest.csv',v3)
            write_csv(vp/'roboflow_v3_manifest.csv',v3)
            runner=drive/'audit_runner.py';runner.write_text(textwrap.dedent(AUDIT_RUNNER),encoding='utf-8')
            env=os.environ.copy();env['PYTHONPATH']=str(HERE)
            result=subprocess.run([sys.executable,'-u',str(runner),str(root),str(drive)],env=env,capture_output=True,text=True,timeout=60)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            self.assertIn('[audit 1/34] Reading',result.stdout)
            self.assertIn('[audit 34/34] Hash OK',result.stdout)
            self.assertIn('[audit] COMPLETE: 34/34',result.stdout)
            rows=read_csv(root/'03_METADATA/inventory.csv');self.assertEqual(len(rows),34)
            for r in rows:self.assertEqual(r['source_sha256'],hashlib.sha256(Path(r['image_path']).read_bytes()).hexdigest())

if __name__=='__main__':unittest.main()

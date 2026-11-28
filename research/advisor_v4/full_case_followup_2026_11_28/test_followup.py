import json
import sys
import tempfile
import unittest
from pathlib import Path
from PIL import Image

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
sys.path.insert(0,str(HERE))
from fashionfit_v4.data import write_csv,write_json,sha
from run_full_reference import CASES,plan,import_diagnostic
from review_full_comparison import prepare,evaluate,RUNS

class Followup(unittest.TestCase):
    def fixture(self,root):
        source=root/'source.png';target=root/'target.png';old=root/'old.png'
        for p,color in [(source,'red'),(target,'blue'),(old,'green')]:Image.new('RGB',(20,30),color).save(p)
        write_csv(root/'05_SPLITS/frozen.csv',[dict(image_id='s',split='test',image_path=str(source)),dict(image_id='t',split='test',image_path=str(target))])
        cases=[dict(case_id=c,mode='upper_body',scenario='adult_to_adult',source_image_id='s',target_image_id='t') for c in CASES]
        rows=[dict(case_id=c,scenario='adult_to_adult',source_image_id='s',target_image_id='t',status='succeeded',output_id='old__'+c,output_path=str(old),output_sha256=sha(old),reference_path=str(source),person_path=str(target),seconds='1',model_id='test',condition='baseline') for c in CASES]
        protocol=dict(model='fashn_vton_1_5',lora=None,cases=cases,author_code='pin',checkpoint_revision='weight',seed=42,steps=30,guidance=1.5,inputs={'s':dict(image=sha(source)),'t':dict(image=sha(target))})
        for run in RUNS:
            write_csv(root/'10_RUNS'/run/'outputs.csv',[dict(r,output_id=run+'__'+r['case_id']) for r in rows])
        write_json(root/'10_RUNS/benchmark_baseline_fashn_vton_1_5/protocol.json',protocol)
        return source,target,old

    def test_full_plan_checks_all_twenty_and_exposure(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);self.fixture(root);p=plan(root)
            self.assertEqual(len(p['selected_cases']),20)
            self.assertEqual(p['category'],'tops')
            rows=[dict(image_id='s',split='train',image_path=str(root/'source.png')),dict(image_id='t',split='test',image_path=str(root/'target.png'))]
            write_csv(root/'05_SPLITS/frozen.csv',rows)
            with self.assertRaises(ValueError):plan(root)

    def test_diagnostic_reuse_verifies_pixels_settings_and_output(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);self.fixture(root);p=plan(root);p.update(gpu_name='Tesla T4',precision='bfloat16')
            donor=root/'10_RUNS/reference_strategy_fashn_modelphoto_v1';donor.mkdir(parents=True)
            d=dict(p);d['selected_cases']=p['selected_cases'][:1];write_json(donor/'protocol.json',d)
            import hashlib
            sig=hashlib.sha256(json.dumps(d,sort_keys=True).encode()).hexdigest()
            output=donor/'C001.png';Image.new('RGB',(20,30),'white').save(output)
            r=dict(case_id='C001',scenario='adult_to_adult',source_image_id='s',target_image_id='t',output_id='diagnostic_C001',output_path=str(output),output_sha256=sha(output),status='succeeded',protocol=sig,seed=42,category='tops',garment_photo_type='model',gpu_name='Tesla T4',precision='bfloat16')
            write_csv(donor/'outputs.csv',[r]);write_json(output.with_suffix('.json'),r)
            out=root/'new/C001.png'
            copied=import_diagnostic(root,p,p['selected_cases'][0],out,'newsignature')
            self.assertEqual(sha(out),sha(output));self.assertEqual(copied['reused_from_output_id'],'diagnostic_C001')
            Image.new('RGB',(20,30),'black').save(output)
            with self.assertRaises(ValueError):import_diagnostic(root,p,p['selected_cases'][0],out,'newsignature')

    def test_generation_orchestration_reuses_eight_generates_twelve_then_resumes(self):
        # Test-only colored images and mock adapter: no model, CUDA or inference runs.
        with tempfile.TemporaryDirectory() as td:
            from unittest.mock import patch
            from types import SimpleNamespace
            from run_full_reference import run,signature,RUN_NAME
            from fashionfit_v4.data import read_csv
            root=Path(td);source,target,_=self.fixture(root);config=plan(root)
            config.update(gpu_name='Tesla T4',precision='bfloat16')
            selected={'C001','C005','C006','C008','C009','C013','C017','C018'}
            config['selected_cases']=[c for c in config['selected_cases'] if c['case_id'] in selected]
            donor=root/'10_RUNS/reference_strategy_fashn_modelphoto_v1';write_json(donor/'protocol.json',config)
            rows=[]
            for c in config['selected_cases']:
                p=donor/(c['case_id']+'.png');Image.new('RGB',(20,30),'purple').save(p)
                r=dict(case_id=c['case_id'],scenario=c['scenario'],source_image_id='s',target_image_id='t',output_id='diag__'+c['case_id'],output_path=str(p),output_sha256=sha(p),status='succeeded',protocol=signature(config),seed=42,category='tops',garment_photo_type='model',gpu_name='Tesla T4',precision='bfloat16',reference_path=str(source),person_path=str(target),seconds=1,model_id='fashn_vton_1_5',condition='original_model_photo')
                write_json(p.with_suffix('.json'),r);rows.append(r)
            write_csv(donor/'outputs.csv',rows);before=sha(donor/'outputs.csv')
            calls=[]
            class Adapter:
                COMMIT_SHA='pin';HF_REVISION='weight'
                def load(self):pass
                def run_tryon(self,*a,**kw):
                    calls.append(kw);return dict(image=Image.new('RGB',(20,30),'orange'),seconds=1,peak_vram_mb=1)
            torch=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:True,get_device_name=lambda _: 'Tesla T4',is_bf16_supported=lambda:True,empty_cache=lambda:None))
            with patch.dict(sys.modules,{'torch':torch,'fashionfit_v4.fashn':SimpleNamespace(FashnVtonAdapter=Adapter)}):
                run(root);self.assertEqual(len(calls),12)
                run(root);self.assertEqual(len(calls),12)
            status=json.loads((root/'10_RUNS'/RUN_NAME/'STATUS.json').read_text())
            self.assertEqual(status['reused'],8);self.assertEqual(status['newly_generated'],12);self.assertTrue(status['complete'])
            self.assertEqual(sha(donor/'outputs.csv'),before)
            self.assertEqual(len(read_csv(root/'10_RUNS'/RUN_NAME/'outputs.csv')),20)
            Image.new('RGB',(20,30),'black').save(root/'10_RUNS'/RUN_NAME/'outputs/C001.png')
            with patch.dict(sys.modules,{'torch':torch,'fashionfit_v4.fashn':SimpleNamespace(FashnVtonAdapter=Adapter)}):
                with self.assertRaisesRegex(ValueError,'changed output'):run(root)
            failed_status=json.loads((root/'10_RUNS'/RUN_NAME/'STATUS.json').read_text())
            self.assertFalse(failed_status['complete']);self.assertEqual(failed_status['invalid_saved_outputs'],['C001'])

    def test_review_has_eighty_unique_entries_and_same_source_no_condition_key(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);self.fixture(root);folder=prepare(root)
            rows=__import__('fashionfit_v4.data',fromlist=['read_csv']).read_csv(folder/'private/KEY.csv')
            self.assertEqual(len(rows),80);self.assertEqual(len({r['blind_id'] for r in rows}),80)
            self.assertTrue(all(r['review_reference_path']==str(root/'source.png') for r in rows))
            import zipfile
            with zipfile.ZipFile(folder/'REVIEW_mutee.zip') as z:
                self.assertFalse(any('private' in x.lower() or 'key' in x.lower() for x in z.namelist()))
            summary=evaluate(root)
            self.assertEqual(summary['complete_two_reviewer_outputs'],0)
            self.assertFalse(summary['all_human_reviews_complete'])

    def test_review_refuses_missing_case_and_changed_inputs_or_results(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);_,_,out=self.fixture(root)
            Image.new('RGB',(20,30),'black').save(out)
            with self.assertRaises(ValueError):prepare(root)

    def test_review_refuses_incomplete_run_before_creating_packet(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);self.fixture(root)
            from fashionfit_v4.data import read_csv
            p=root/'10_RUNS'/RUNS[-1]/'outputs.csv';write_csv(p,read_csv(p)[:-1])
            with self.assertRaisesRegex(ValueError,'all 20'):prepare(root)
            self.assertFalse((root/'11_REPORTS/blind_full20_v2/private/packet_lock.json').exists())

    def test_review_refuses_modified_blind_key(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);self.fixture(root);folder=prepare(root)
            from fashionfit_v4.data import read_csv
            p=folder/'private/KEY.csv';rows=read_csv(p)
            rows[0]['output_id'],rows[1]['output_id']=rows[1]['output_id'],rows[0]['output_id']
            write_csv(p,rows)
            with self.assertRaisesRegex(ValueError,'Blind key'):evaluate(root)

    def test_real_two_reviewer_rows_produce_paired_results_scope_failure_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);self.fixture(root);folder=prepare(root)
            from fashionfit_v4.data import read_csv
            for who in ['mutee','abdullah']:
                rows=read_csv(folder/f'reviews_{who}.csv')
                for r in rows:
                    r.update(design_score='4',silhouette_score='4',identity_score='4',artifact_score='4',scope_score='4',major_artifact='false',scope_violation='false',reviewed_at='2026-11-28')
                rows[0]['scope_violation']='true'
                write_csv(folder/f'reviews_{who}.csv',rows)
            result=evaluate(root)
            self.assertTrue(result['all_human_reviews_complete'])
            self.assertEqual(len(read_csv(folder/'results/paired_case_deltas.csv')),40)
            groups=[r for r in read_csv(folder/'results/per_condition_and_scenario.csv') if r['scenario']=='ALL']
            self.assertLess(sum(int(r['accepted_by_both']) for r in groups),80)
            # Re-preparing must never clear human scores.
            prepare(root)
            self.assertEqual(read_csv(folder/'reviews_mutee.csv')[0]['scope_violation'],'true')

if __name__=='__main__':unittest.main()

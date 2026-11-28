"""All 20 existing cases, with verified reuse of the eight diagnostic outputs."""
import argparse
import gc
import hashlib
import json
import shutil
from pathlib import Path
from PIL import Image
import reference_control_base as base
from fashionfit_v4.data import read_csv,write_csv,write_json,sha,freeze

CASES=tuple(f'C{i:03}' for i in range(1,21))
RUN_NAME='reference_strategy_fashn_modelphoto_full20_v1'
DIAGNOSTIC='reference_strategy_fashn_modelphoto_v1'
base.SELECTED=CASES
base.RUN_NAME=RUN_NAME

def signature(config):
    return hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()

def plan(root):
    config=base.plan(root)
    config['selection']='All 20 original frozen cases; exploratory extension following inspection of eight diagnostic cases, not a fresh confirmatory holdout'
    config['reuse_policy']='Reuse verified diagnostic outputs only when inputs, model/settings, GPU and precision match; preserve ancestry'
    config['required_diagnostic_protocol_sha256']=sha(root/'10_RUNS'/DIAGNOSTIC/'protocol.json') if (root/'10_RUNS'/DIAGNOSTIC/'protocol.json').exists() else None
    return config

def import_diagnostic(root,config,case,output,new_signature):
    donor=root/'10_RUNS'/DIAGNOSTIC
    if not (donor/'outputs.csv').exists():return None
    matches=[r for r in read_csv(donor/'outputs.csv') if r['case_id']==case['case_id']]
    if not matches:return None
    if len(matches)!=1:raise ValueError('Duplicate diagnostic case')
    d=json.loads((donor/'protocol.json').read_text())
    if config.get('required_diagnostic_protocol_sha256') and sha(donor/'protocol.json')!=config['required_diagnostic_protocol_sha256']:
        raise ValueError('Diagnostic protocol changed')
    keys=['model','author_code','checkpoint_revision','seed','steps','guidance','category','garment_photo_type','gpu_name','precision','frozen_split_sha256','baseline_protocol_sha256']
    if any(d.get(k)!=config.get(k) for k in keys):raise ValueError('Diagnostic settings/hardware differ; use the same T4 GPU and original settings')
    selected=[c for c in d['selected_cases'] if c['case_id']==case['case_id']]
    if selected!=[case]:raise ValueError('Diagnostic case/input pairing differs')
    for k in ['source_image_id','target_image_id']:
        iid=case[k]
        if d['inputs'][iid]!=config['inputs'][iid]:raise ValueError('Diagnostic input pixels differ')
    r=matches[0];old=Path(r['output_path']);meta=old.with_suffix('.json')
    checked=base.reusable(old,meta,signature(d))
    if checked is None or any(str(v)!=r.get(k) for k,v in checked.items()):
        raise ValueError('Diagnostic output/sidecar changed or failed')
    if any(r.get(k)!=str(case[k]) for k in ['case_id','scenario','source_image_id','target_image_id']):raise ValueError('Diagnostic output identity differs')
    if r.get('garment_photo_type')!='model' or r.get('category')!='tops':raise ValueError('Wrong diagnostic input mode')
    output.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(old,output)
    new=dict(r,output_id=RUN_NAME+'__'+case['case_id'],output_path=str(output),protocol=new_signature,
        reused_from_output_id=r['output_id'],reused_from_protocol=r['protocol'],execution_origin='verified_diagnostic_reuse')
    write_json(output.with_suffix('.json'),new)
    return new

def status(root,config):
    folder=root/'10_RUNS'/RUN_NAME
    rows=read_csv(folder/'outputs.csv') if (folder/'outputs.csv').exists() else []
    success=[];invalid=[]
    for r in rows:
        if r['status']!='succeeded':continue
        if Path(r['output_path']).is_file() and sha(r['output_path'])==r['output_sha256']:success.append(r)
        else:invalid.append(r['case_id'])
    result=dict(planned=20,succeeded=len(success),failed=sum(r['status']=='failed' for r in rows),
        invalid_saved_outputs=invalid,
        not_run=20-len(rows),reused=sum(r.get('execution_origin')=='verified_diagnostic_reuse' for r in success),
        newly_generated=sum(r.get('execution_origin')=='new_generation' for r in success),
        complete=len(success)==20,formal_full_lehenga_tested=False,human_evaluation_complete=False,
        interpretation='exploratory appearance-transfer comparison; no fit, exact fidelity or independent-person claim')
    write_json(folder/'STATUS.json',result);print(json.dumps(result,indent=2),flush=True)
    return result

def run(root):
    config=plan(root)
    import torch
    from fashionfit_v4.fashn import FashnVtonAdapter
    if not torch.cuda.is_available():raise RuntimeError('Run generation on Colab GPU only')
    if FashnVtonAdapter.COMMIT_SHA!=config['author_code'] or FashnVtonAdapter.HF_REVISION!=config['checkpoint_revision']:raise ValueError('Model pin differs')
    config.update(gpu_name=torch.cuda.get_device_name(0),precision='bfloat16' if torch.cuda.is_bf16_supported() else 'float32')
    folder=root/'10_RUNS'/RUN_NAME;freeze(folder/'protocol.json',config);sig=signature(config)
    records=read_csv(folder/'outputs.csv') if (folder/'outputs.csv').exists() else []
    adapter=None
    try:
        for n,case in enumerate(config['selected_cases'],1):
            cid=case['case_id'];output=folder/'outputs'/(cid+'.png');meta=output.with_suffix('.json')
            r=base.reusable(output,meta,sig)
            if r is None and (output.exists() or meta.exists()):
                raise ValueError('Incomplete/changed output exists; preserve and investigate: '+cid)
            if r is None:r=import_diagnostic(root,config,case,output,sig)
            if r is not None:
                records=[x for x in records if x['case_id']!=cid]+[r];write_csv(folder/'outputs.csv',records)
                base.gallery(folder,case,r);print(f'[{n}/20] Verified reuse: {cid}',flush=True);continue
            if adapter is None:
                print('Loading pinned FASHN; existing models may take a few minutes to load.',flush=True)
                adapter=FashnVtonAdapter();adapter.load()
            r=dict(output_id=RUN_NAME+'__'+cid,case_id=cid,scenario=case['scenario'],model_id='fashn_vton_1_5',condition='original_model_photo',
                source_image_id=case['source_image_id'],target_image_id=case['target_image_id'],reference_path=config['inputs'][case['source_image_id']]['path'],
                person_path=config['inputs'][case['target_image_id']]['path'],output_path=str(output),status='failed',error='',seed=config['seed'],category='tops',
                garment_photo_type='model',protocol=sig,gpu_name=config['gpu_name'],precision=config['precision'],execution_origin='new_generation',reused_from_output_id='',reused_from_protocol='')
            try:
                print(f'[{n}/20] Generating {cid}',flush=True)
                with Image.open(r['person_path']) as t,Image.open(r['reference_path']) as s:
                    result=adapter.run_tryon(t.convert('RGB'),s.convert('RGB'),category='tops',garment_photo_type='model',num_timesteps=config['steps'],guidance_scale=config['guidance'],seed=config['seed'])
                output.parent.mkdir(parents=True,exist_ok=True);result['image'].save(output)
                r.update(status='succeeded',output_sha256=sha(output),seconds=result['seconds'],peak_vram_mb=result['peak_vram_mb'])
                write_json(meta,r);base.gallery(folder,case,r)
            except Exception as e:
                r['error']=str(e);records=[x for x in records if x['case_id']!=cid]+[r];write_csv(folder/'outputs.csv',records);raise
            records=[x for x in records if x['case_id']!=cid]+[r];write_csv(folder/'outputs.csv',records)
    finally:
        if adapter is not None:del adapter
        gc.collect();torch.cuda.empty_cache();status(root,config)

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    if a.dry_run:print(json.dumps(plan(a.root),indent=2))
    else:run(a.root)

if __name__=='__main__':main()

"""Diagnostic reference-workflow control on existing held-out cases; Colab GPU only.

Compare original model photo + official model mode against the already-saved
pseudo cutout + flat-lay mode. This changes a reference-preparation strategy,
not only a single numeric argument. No improvement is assumed.
"""
import argparse
import gc
import hashlib
import json
import time
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw
from fashionfit_v4.data import read_csv,write_csv,write_json,sha,freeze

SELECTED=('C001','C005','C006','C008','C009','C013','C017','C018')
RUN_NAME='reference_strategy_fashn_modelphoto_v1'

def plan(root):
    base=root/'10_RUNS/benchmark_baseline_fashn_vton_1_5'
    original=json.loads((base/'protocol.json').read_text())
    if original['model']!='fashn_vton_1_5' or original.get('lora') is not None:
        raise ValueError('Expected the original no-LoRA FASHN run')
    by_case={r['case_id']:r for r in read_csv(base/'outputs.csv')}
    planned={r['case_id']:r for r in original['cases']}
    index={r['image_id']:r for r in read_csv(root/'05_SPLITS/frozen.csv')}
    selected=[];inputs={}
    for case_id in SELECTED:
        print('[control plan] Checking saved case and input hashes:',case_id,flush=True)
        if case_id not in by_case: raise ValueError('Missing prespecified diagnostic case: '+case_id)
        r=by_case[case_id]
        if case_id not in planned or planned[case_id]['mode']!='upper_body':
            raise ValueError('This diagnostic requires the original upper-garment case: '+case_id)
        if any(r[k]!=planned[case_id][k] for k in ['source_image_id','target_image_id','scenario']):
            raise ValueError('Baseline case metadata differs from its frozen protocol: '+case_id)
        if r['status']!='succeeded' or sha(r['output_path'])!=r['output_sha256']:
            raise ValueError('Original comparison output missing/changed: '+case_id)
        for key in ['source_image_id','target_image_id']:
            iid=r[key]
            if iid not in index or index[iid]['split']!='test':
                raise ValueError('Reference control must use existing held-out images: '+iid)
            path=index[iid]['image_path'];digest=sha(path)
            if digest!=original['inputs'][iid]['image']:
                raise ValueError('Source/recipient pixels changed since Notebook 03: '+iid)
            inputs[iid]=dict(image=digest,path=path)
        selected.append(dict(case_id=case_id,scenario=r['scenario'],source_image_id=r['source_image_id'],target_image_id=r['target_image_id'],baseline_output_path=r['output_path'],baseline_output_sha256=r['output_sha256'],baseline_reference_path=r['reference_path']))
    config=dict(study=RUN_NAME,selected_cases=selected,inputs=inputs,baseline_protocol_sha256=sha(base/'protocol.json'),
        model=original['model'],author_code=original['author_code'],checkpoint_revision=original['checkpoint_revision'],
        seed=original['seed'],steps=original['steps'],guidance=original['guidance'],category='tops',garment_photo_type='model',
        change='original source model photo + official model processing versus pseudo-cutout + flat-lay processing',
        selection='Prespecified diagnostic follow-up after inspecting Notebook03; not an independent unbiased benchmark',
        frozen_split_sha256=sha(root/'05_SPLITS/frozen.csv'))
    return config

def reusable(output,sidecar,signature):
    if not output.is_file() or not sidecar.is_file(): return None
    r=json.loads(sidecar.read_text())
    if r.get('status')=='succeeded' and r.get('protocol')==signature and sha(output)==r.get('output_sha256'): return r
    return None

def gallery(folder,case,record):
    pane=Image.new('RGB',(1500,470),'white');draw=ImageDraw.Draw(pane)
    paths=[record['reference_path'],case['baseline_reference_path'],record['person_path'],case['baseline_output_path'],record['output_path']]
    labels=['Original source model photo','Old pseudo garment cutout','Recipient','Existing FASHN cutout result','New FASHN model-photo result']
    for i,(path,label) in enumerate(zip(paths,labels)):
        with Image.open(path) as image: im=ImageOps.contain(image.convert('RGB'),(298,420))
        draw.text((300*i+3,26),label,fill='black');pane.paste(im,(300*i+(300-im.width)//2,47))
    draw.text((4,4),case['case_id']+' '+case['scenario']+' | diagnostic reference workflow comparison',fill='black')
    p=folder/'galleries'/(case['case_id']+'.jpg');p.parent.mkdir(parents=True,exist_ok=True);pane.save(p,quality=95)

def report(root,config):
    folder=root/'10_RUNS'/RUN_NAME;path=folder/'outputs.csv'
    rows=read_csv(path) if path.exists() else []
    counts={s:sum(r['status']==s for r in rows) for s in ['succeeded','failed','filtered']}
    status=dict(planned=len(SELECTED),**counts,not_run=len(SELECTED)-len(rows),smoke_cases=list(SELECTED[:2]),
        formal_full_lehenga_tested=False,human_ratings_available=False,
        conclusion='Inspect paired galleries. This diagnostic has no paired target GT and does not establish try-on accuracy, sizing or full bridal coverage.')
    write_json(folder/'STATUS.json',status)
    print(json.dumps(status,indent=2),flush=True)
    return status

def run(root,limit):
    config=plan(root)
    import torch
    from fashionfit_v4.fashn import FashnVtonAdapter
    if not torch.cuda.is_available(): raise RuntimeError('Run only on Colab GPU; never on the laptop CPU.')
    if (FashnVtonAdapter.COMMIT_SHA!=config['author_code'] or FashnVtonAdapter.HF_REVISION!=config['checkpoint_revision']):
        raise ValueError('The adapter model/source pin differs from the Notebook03 comparison')
    folder=root/'10_RUNS'/RUN_NAME
    config['gpu_name']=torch.cuda.get_device_name(0)
    config['precision']='bfloat16' if torch.cuda.is_bf16_supported() else 'float32'
    freeze(folder/'protocol.json',config)
    signature=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    path=folder/'outputs.csv';records=read_csv(path) if path.exists() else []
    adapter=None
    try:
        for case in config['selected_cases'][:limit]:
            case_id=case['case_id'];output=folder/'outputs'/(case_id+'.png');sidecar=output.with_suffix('.json')
            old=reusable(output,sidecar,signature)
            if old:
                records=[r for r in records if r['case_id']!=case_id]+[old];write_csv(path,records)
                gallery(folder,case,old);print('Verified resume:',case_id,flush=True);continue
            if adapter is None:
                print('Loading pinned official FASHN. First model download/load may take several minutes.',flush=True)
                adapter=FashnVtonAdapter();adapter.load()
            source=config['inputs'][case['source_image_id']]['path'];target=config['inputs'][case['target_image_id']]['path']
            record=dict(output_id=RUN_NAME+'__'+case_id,case_id=case_id,scenario=case['scenario'],model_id='fashn_vton_1_5',
                condition='original_model_photo',source_image_id=case['source_image_id'],target_image_id=case['target_image_id'],
                reference_path=source,person_path=target,output_path=str(output),status='failed',error='',seed=config['seed'],
                category='tops',garment_photo_type='model',protocol=signature,gpu_name=config['gpu_name'],precision=config['precision'])
            try:
                print(f'[control] Generating {case_id} from original source photo; no pseudo cutout.',flush=True)
                with Image.open(target) as t,Image.open(source) as s:
                    result=adapter.run_tryon(t.convert('RGB'),s.convert('RGB'),category='tops',garment_photo_type='model',num_timesteps=config['steps'],guidance_scale=config['guidance'],seed=config['seed'])
                output.parent.mkdir(parents=True,exist_ok=True);result['image'].save(output)
                record.update(status='succeeded',output_sha256=sha(output),seconds=result['seconds'],peak_vram_mb=result['peak_vram_mb'])
                write_json(sidecar,record)
                gallery(folder,case,record)
            except Exception as e:
                record['error']=str(e)
                records=[r for r in records if r['case_id']!=case_id]+[record];write_csv(path,records)
                raise
            records=[r for r in records if r['case_id']!=case_id]+[record];write_csv(path,records)
            print(f'[control] Saved {case_id}; {record["seconds"]:.1f}s',flush=True)
    finally:
        if adapter is not None: del adapter
        gc.collect();torch.cuda.empty_cache()
        report(root,config)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--limit',type=int,choices=[2,8],default=2)
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    if args.dry_run:
        config=plan(args.root);print(json.dumps(config,indent=2));return
    run(args.root,args.limit)

if __name__=='__main__':main()

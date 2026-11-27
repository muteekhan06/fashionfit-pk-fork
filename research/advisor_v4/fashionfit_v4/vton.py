"""Author-model, per-scenario VTON runs; no silent checkpoint fallback."""
import gc
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps,ImageDraw
from .data import read_csv,write_csv,write_json,sha,freeze
from .protocol import scenario,build_mask
from .segmentation import Parser,BASE,REVISION,checkpoint_digest

def cases(root,n=4):
    path=root/'05_SPLITS/cases.csv'
    index=root/'05_SPLITS/frozen.csv'
    if not index.exists(): raise FileNotFoundError('Import reviewed labels and freeze splits before selecting cases.')
    rows=read_csv(index)
    attributes=root/'04_ANNOTATION/garment_attributes.csv'
    attrs={r['image_id']:r for r in read_csv(attributes)} if attributes.exists() else {}
    rows=[dict(r,**{k:v for k,v in attrs.get(r['image_id'],{}).items() if k not in {'image_id','domain'}}) for r in rows]
    rows=[r for r in rows if (r.get('case_eligible') or 'true').strip().lower()=='true']
    rows=[r for r in rows if r.get('single_person')=='true' and r.get('age_group')==('child' if r['domain']=='kids_ethnic' else 'adult')]
    rows=[r for r in rows if r['split']=='test']
    pools={d:[r for r in rows if r['domain']==d] for d in ('adult_pret','kids_ethnic','wedding_formals')}
    plan=[]; pending=[]
    for donor,target,mode in [('adult_pret','adult_pret','upper_body'),('kids_ethnic','kids_ethnic','upper_body'),
            ('adult_pret','kids_ethnic','upper_body'),('kids_ethnic','adult_pret','upper_body'),
            ('wedding_formals','adult_pret','upper_body'),('wedding_formals','adult_pret','flared_lehenga')]:
        if not pools[target]:
            pending.append(dict(scenario=scenario(donor,target,mode),reason='No eligible held-out recipient with verified catalog cohort and adequate image coverage'))
            continue
        for i,t in enumerate(pools[target][:n]):
            donors=[r for r in pools[donor] if r['family_id']!=t['family_id']]
            if mode=='flared_lehenga': donors=[r for r in donors if r.get('garment_type')=='lehenga_choli']
            if not donors:
                pending.append(dict(scenario=scenario(donor,target,mode),reason='Need confirmed different-SKU lehenga/choli references' if mode=='flared_lehenga' else 'No eligible source'))
                break
            s=donors[i%len(donors)]
            plan.append(dict(case_id=f'C{len(plan)+1:03}',source_image_id=s['image_id'],target_image_id=t['image_id'],
                source_domain=donor,target_domain=target,scenario=scenario(donor,target,mode),mode=mode,
                source_family=s['family_id'],target_family=t['family_id'],reference_type='visible_fabric_pseudo_reference',
                age_evidence='catalog domain; human reviewers must verify single recipient and intended age group'))
    write_json(root/'05_SPLITS/pending_scenarios.json',pending)
    if pending: print('Some mandatory scenarios remain pending data:',pending)
    if path.exists() and read_csv(path)!=plan:
        if any((root/'10_RUNS').glob('*/protocol.json')):
            raise ValueError('Case inputs changed after generation started. Use a new study root; preserve existing evidence.')
    fields=['case_id','source_image_id','target_image_id','source_domain','target_domain','scenario','mode','source_family','target_family','reference_type','age_evidence']
    write_csv(path,plan,fields); return plan

def case_gallery(root):
    plan=cases(root); index={r['image_id']:r for r in read_csv(root/'03_METADATA/inventory.csv')}
    folder=root/'05_SPLITS/case_review'; folder.mkdir(parents=True,exist_ok=True)
    print(f'Preparing {len(plan)} case-review pairs from Drive images...',flush=True)
    for number,c in enumerate(plan,1):
        print(f"[case {number}/{len(plan)}] {c['case_id']} {c['scenario']}",flush=True)
        p=Image.new('RGB',(600,440),'white'); draw=ImageDraw.Draw(p)
        for i,key in enumerate(['source_image_id','target_image_id']):
            im=Image.open(index[c[key]]['image_path']).convert('RGB'); im=ImageOps.contain(im,(300,400)); p.paste(im,(300*i,30))
        draw.text((5,5),c['case_id']+' '+c['scenario']+' | source outfit -> recipient',fill='black'); p.save(folder/(c['case_id']+'.jpg'))
    print('Review intended age group, one recipient, body coverage and different garments before generation:',folder,flush=True)

def run(root,model_name='catvton',parser_kind='baseline',ablation=False,lora=None):
    import torch
    from .catvton import CatVtonAdapter
    from .fashn import FashnVtonAdapter
    if not torch.cuda.is_available(): raise RuntimeError('Use Colab GPU')
    if parser_kind not in {'baseline','universal'}: raise ValueError('VTON target-mask conditions support baseline or universal; gold is a segmentation benchmark arm only.')
    inventory={r['image_id']:r for r in read_csv(root/'03_METADATA/inventory.csv')}
    reviewed_path=root/'05_SPLITS/frozen.csv'
    if reviewed_path.exists(): inventory.update({r['image_id']:r for r in read_csv(reviewed_path)})
    plan=cases(root)
    if not plan: raise ValueError('No verified cases. Complete garment_attributes.csv and run cases first.')
    if model_name=='fashn_vton_1_5' and parser_kind!='baseline': raise ValueError('FASHN is mask-free: do not label it a target-mask adaptation.')
    if ablation:
        # One fixed case per scenario, three target-mask conditions: 18 outputs.
        chosen={}
        for c in plan: chosen.setdefault(c['scenario'],c)
        plan=list(chosen.values())
        if len(plan)!=6: raise ValueError('Complete the pending mandatory scenarios before the final ablation; do not label partial coverage complete.')
        parser_kinds=['baseline','universal','manual']
        if model_name!='catvton': raise ValueError('FASHN does not accept this external target-mask ablation')
    else: parser_kinds=[parser_kind]
    checkpoint=root/'09_MODELS/universal_b2/best_checkpoint'
    if 'universal' in parser_kinds and not (checkpoint/'config.json').exists(): raise FileNotFoundError('Universal checkpoint missing; run 02 after all three reviewed domains are imported.')
    if 'manual' in parser_kinds and any(not inventory[c['target_image_id']].get('mask_path') for c in plan): raise ValueError('Manual mask ablation requires reviewed target GT')
    run_name=('mask_ablation' if ablation else 'benchmark_'+parser_kind)+'_'+model_name+('_lora' if lora else '')
    folder=root/'10_RUNS'/run_name; folder.mkdir(parents=True,exist_ok=True)
    config=dict(cases=plan,model=model_name,parser_kinds=parser_kinds,seed=42,steps=30,guidance=2.5 if model_name=='catvton' else 1.5,
        author_code=CatVtonAdapter.CODE_REVISION if model_name=='catvton' else FashnVtonAdapter.COMMIT_SHA,
        checkpoint_revision=CatVtonAdapter.HF_REVISION if model_name=='catvton' else FashnVtonAdapter.HF_REVISION,
        universal_checkpoint=checkpoint_digest(checkpoint) if 'universal' in parser_kinds else None,
        lora=checkpoint_digest(lora) if lora else None,
        inputs={i:dict(image=sha(inventory[i]['image_path']),mask=sha(inventory[i]['mask_path']) if inventory[i].get('mask_path') else None)
                for c in plan for i in [c['source_image_id'],c['target_image_id']]})
    freeze(folder/'protocol.json',config)
    signature=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    refs={}; targets={}; masks={}
    # Freeze source references with reviewed GT where available, otherwise baseline.
    parser=Parser(); parser.load()
    for c in plan:
        s=inventory[c['source_image_id']]; t=inventory[c['target_image_id']]
        source=Image.open(s['image_path']).convert('RGB'); target=Image.open(t['image_path']).convert('RGB')
        gt=np.asarray(Image.open(s['mask_path'])) if s.get('mask_path') else parser.predict(source)
        keep=np.isin(gt,[1] if c['mode']=='upper_body' else [1,2])
        if not keep.any(): raise ValueError(f'Empty source reference for {c["case_id"]}. Inspect the donor image and labels.')
        ref=Image.fromarray(np.where(keep[:,:,None],np.asarray(source),255).astype(np.uint8))
        rp=folder/'references'/(c['case_id']+'.png'); rp.parent.mkdir(parents=True,exist_ok=True); ref.save(rp)
        refs[c['case_id']]=rp; targets[c['case_id']]=target
        if 'baseline' in parser_kinds or model_name=='fashn_vton_1_5':
            masks[(c['case_id'],'baseline')]=build_mask(parser.predict(target),c['mode'])
    del parser; gc.collect(); torch.cuda.empty_cache()
    if 'universal' in parser_kinds:
        parser=Parser(checkpoint,'universal'); parser.load()
        for c in plan: masks[(c['case_id'],'universal')]=build_mask(parser.predict(targets[c['case_id']]),c['mode'])
        del parser; gc.collect(); torch.cuda.empty_cache()
    if 'manual' in parser_kinds:
        for c in plan: masks[(c['case_id'],'manual')]=build_mask(np.asarray(Image.open(inventory[c['target_image_id']]['mask_path'])),c['mode'])
    adapter=CatVtonAdapter() if model_name=='catvton' else FashnVtonAdapter(); adapter.load()
    if lora:
        if model_name!='catvton': raise ValueError('LoRA arm is only implemented for genuine CatVTON')
        from peft import PeftModel
        adapter.pipe.unet=PeftModel.from_pretrained(adapter.pipe.unet,str(lora)).eval()
    if hasattr(adapter,'CODE_REVISION'): config['author_code']=adapter.CODE_REVISION
    manifest=folder/'outputs.csv'; rows=read_csv(manifest) if manifest.exists() else []
    for c in plan:
        for condition in parser_kinds:
            key=c['case_id']+'__'+condition; output=folder/'outputs'/(key+'.png'); output.parent.mkdir(parents=True,exist_ok=True)
            sidecar=output.with_suffix('.json')
            if output.exists() and sidecar.exists():
                m=json.loads(sidecar.read_text())
                if m.get('protocol')==signature and m.get('output_sha256')==sha(output) and m.get('status')=='succeeded':
                    rows=[r for r in rows if r['output_id']!=m['output_id']]+[m]; write_csv(manifest,rows)
                    print('Resume',key); continue
            record=dict(output_id=run_name+'__'+key,case_id=c['case_id'],scenario=c['scenario'],model_id=model_name,
                condition=condition if model_name=='catvton' else 'internal_maskless',source_domain=c['source_domain'],target_domain=c['target_domain'],
                source_image_id=c['source_image_id'],target_image_id=c['target_image_id'],mode=c['mode'],seed=42,
                reference_path=str(refs[c['case_id']]),person_path=inventory[c['target_image_id']]['image_path'],output_path=str(output),
                protocol=signature,checkpoint=getattr(adapter,'HF_REVISION',''),status='failed',error='',seconds=None,peak_vram_mb=None)
            try:
                reference=Image.open(refs[c['case_id']]).convert('RGB'); person=targets[c['case_id']]
                if model_name=='catvton':
                    m=masks[(c['case_id'],condition)]
                    if not np.any(m): raise ValueError('Empty target edit mask')
                    result=adapter.run_tryon(person,reference,Image.fromarray(m),seed=42)
                    mp=folder/'masks'/(key+'.png'); mp.parent.mkdir(parents=True,exist_ok=True); Image.fromarray(m).save(mp)
                    record['target_mask_sha256']=sha(mp)
                else:
                    category='tops' if c['mode']=='upper_body' else 'one-pieces'
                    result=adapter.run_tryon(person,reference,category=category,garment_photo_type='flat-lay',seed=42)
                result['image'].save(output)
                record.update(status='filtered' if result.get('filtered') else 'succeeded',seconds=result['seconds'],peak_vram_mb=result['peak_vram_mb'],output_sha256=sha(output))
                write_json(sidecar,record)
            except Exception as e:
                record['error']=str(e)
                rows=[r for r in rows if r['output_id']!=record['output_id']]+[record]; write_csv(manifest,rows)
                raise
            rows=[r for r in rows if r['output_id']!=record['output_id']]+[record]; write_csv(manifest,rows)
            print(json.dumps(record),flush=True)
    del adapter; gc.collect(); torch.cuda.empty_cache()
    print('Completed',run_name,'(source cutouts are visible-fabric pseudo references; cross-age is appearance transfer only)')

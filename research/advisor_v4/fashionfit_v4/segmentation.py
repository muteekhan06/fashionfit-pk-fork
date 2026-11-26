"""Colab-only four-class training and per-domain held-out evaluation."""
import gc
import json
import random
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, ImageDraw
from .data import DOMAINS,NAMES,read_csv,write_csv,write_json,sha,freeze,require_domains
from .metrics import confusion,summary

BASE='mattmdjaga/segformer_b2_clothes'
REVISION='584abc1e1d260e23c0fc627c5217a09b2b461046'

def canvas(image,size=512):
    w,h=image.size; scale=min(size/w,size/h); nw,nh=max(1,round(w*scale)),max(1,round(h*scale))
    left,top=(size-nw)//2,(size-nh)//2
    out=Image.new('RGB',(size,size),(128,128,128)); out.paste(image.resize((nw,nh),Image.Resampling.BILINEAR),(left,top))
    return out,(left,top,nw,nh)

def mask_canvas(mask,geometry,size=512):
    left,top,w,h=geometry; out=np.full((size,size),255,dtype=np.uint8)
    out[top:top+h,left:left+w]=np.asarray(Image.fromarray(mask).resize((w,h),Image.Resampling.NEAREST))
    return out

def restored(logits,geo,original_size):
    import torch.nn.functional as F
    logits=F.interpolate(logits.float(),size=(512,512),mode='bilinear',align_corners=False)
    l,t,w,h=geo
    return F.interpolate(logits[:,:,t:t+h,l:l+w],size=(original_size[1],original_size[0]),mode='bilinear',align_corners=False)

class Parser:
    def __init__(self,checkpoint=BASE,kind='baseline'):
        self.checkpoint=str(checkpoint); self.kind=kind; self.model=None
    def load(self):
        import torch
        from transformers import SegformerImageProcessor,SegformerForSemanticSegmentation
        if not torch.cuda.is_available(): raise RuntimeError('Use Colab GPU; no local neural inference.')
        opts={'revision':REVISION} if self.checkpoint==BASE else {}
        self.processor=SegformerImageProcessor.from_pretrained(self.checkpoint,do_resize=False,do_reduce_labels=False,**opts)
        self.model=SegformerForSemanticSegmentation.from_pretrained(self.checkpoint,**opts).to('cuda').eval()
        if self.model.config.num_labels not in {4,18}: raise ValueError('Unsupported parser class head')
        if self.kind=='universal' and self.model.config.num_labels!=4: raise ValueError('Universal checkpoint is not four-class')
    def predict(self,image):
        import torch
        import torch.nn.functional as F
        if self.model is None: self.load()
        if self.kind=='gold':
            prepared=image.resize((512,512),Image.Resampling.BILINEAR); geo=None
        else: prepared,geo=canvas(image)
        inp=self.processor(images=prepared,return_tensors='pt').to('cuda')
        with torch.no_grad():
            logits=self.model(**inp).logits
            logits=restored(logits,geo,image.size) if geo else F.interpolate(logits.float(),size=(image.height,image.width),mode='bilinear',align_corners=False)
            native=logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
        if self.model.config.num_labels==4: return native
        out=np.zeros_like(native); out[np.isin(native,[4,7])]=1; out[np.isin(native,[5,6])]=2; out[native==17]=3
        return out

def checkpoint_digest(path):
    return {p.name:sha(p) for p in sorted(Path(path).glob('*')) if p.suffix in {'.json','.safetensors','.bin'}}

def overlay(image,mask):
    rgb=np.asarray(image).copy(); colors={1:(30,180,110),2:(60,120,240),3:(225,40,90)}
    for k,color in colors.items(): rgb[mask==k]=(rgb[mask==k]*.55+np.asarray(color)*.45).astype(np.uint8)
    return Image.fromarray(rgb)

def evaluate(root,checkpoint,kind,split='test',run_name=None):
    import torch
    rows=[r for r in read_csv(root/'05_SPLITS/frozen.csv') if r['split']==split]
    require_domains(read_csv(root/'05_SPLITS/frozen.csv'))
    adapter=Parser(checkpoint,kind); adapter.load()
    run=root/'10_RUNS'/(run_name or f'{kind}_{split}')
    freeze(run/'protocol.json',dict(checkpoint=checkpoint_digest(checkpoint) if Path(checkpoint).is_dir() else REVISION,
        split=split,split_hash=sha(root/'05_SPLITS/frozen.csv'),kind=kind,geometry='stretch512' if kind=='gold' else 'letterbox512_unpad',
        images=[(r['image_id'],r['mask_sha256']) for r in rows]))
    pooled={d:np.zeros((4,4),dtype=np.int64) for d in DOMAINS}; per=[]
    for r in rows:
        image=Image.open(r['image_path']).convert('RGB'); gt=np.asarray(Image.open(r['mask_path']))
        pred=adapter.predict(image); cm=confusion(pred,gt); pooled[r['domain']]+=cm
        record=summary(cm); per.append(dict(image_id=r['image_id'],domain=r['domain'],sku=r['sku'],
            foreground_miou=record['supported_foreground_miou'],dupatta_gt_pixels=record['per_class']['dupatta']['gt_pixels'],
            dupatta_fp_pixels=record['per_class']['dupatta']['false_positive_pixels']))
        p=run/'predictions'/f"{r['image_id']}.png"; p.parent.mkdir(parents=True,exist_ok=True); Image.fromarray(pred).save(p)
        panel=Image.new('RGB',(900,430),'white')
        for i,im in enumerate([image,overlay(image,gt),overlay(image,pred)]):
            im=ImageOps.contain(im,(300,400)); panel.paste(im,(i*300,25))
        ImageDraw.Draw(panel).text((5,5),'Original | reviewed GT | prediction',fill='black')
        p=run/'overlays'/f"{r['image_id']}.jpg"; p.parent.mkdir(parents=True,exist_ok=True); panel.save(p)
    report={d:dict(N=sum(r['domain']==d for r in rows),**summary(cm)) for d,cm in pooled.items()}
    report['overall']=dict(N=len(rows),**summary(sum(pooled.values())))
    write_json(run/'metrics.json',report); write_csv(run/'per_image.csv',per)
    import os
    os.environ['MPLBACKEND']='Agg'
    import matplotlib.pyplot as plt
    table=[]
    for d,metrics in report.items():
        for name,m in metrics['per_class'].items(): table.append(dict(domain=d,N=metrics['N'],class_name=name,**m))
        cm=np.asarray(metrics['confusion_matrix']); norm=cm/np.maximum(cm.sum(1,keepdims=True),1)
        for label,arr in [('raw',cm),('normalized',norm)]:
            fig,ax=plt.subplots(figsize=(6,5)); im=ax.imshow(arr,cmap='Blues'); ax.set(xticks=range(4),yticks=range(4),xticklabels=NAMES,yticklabels=NAMES,xlabel='Predicted',ylabel='Ground truth',title=f'{kind} {d} {split}')
            for y in range(4):
                for x in range(4): ax.text(x,y,f'{arr[y,x]:.2f}' if label=='normalized' else str(arr[y,x]),ha='center',va='center',fontsize=8)
            fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(run/f'{d}_confusion_{label}.png'); plt.close(fig)
    write_csv(run/'per_class.csv',table)
    del adapter; gc.collect(); torch.cuda.empty_cache()
    print(json.dumps(report,indent=2)); return report

def train(root,epochs=25,seed=42,accum=4,lr=2e-5):
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader,Dataset
    from transformers import SegformerImageProcessor,SegformerForSemanticSegmentation
    if not torch.cuda.is_available(): raise RuntimeError('Colab GPU required')
    rows=read_csv(root/'05_SPLITS/frozen.csv'); require_domains(rows)
    train_rows=[r for r in rows if r['split']=='train']; val_rows=[r for r in rows if r['split']=='val']
    run=root/'09_MODELS/universal_b2'; run.mkdir(parents=True,exist_ok=True)
    old_gold=root.parent/'FashionFit_PK_FYP2_Research/02_SEGFORMER_4CLASS_RUNS/segformer_b2_4class_gold_v1/best_checkpoint'
    if not (old_gold/'config.json').is_file(): raise FileNotFoundError('The verified adult Gold initializer is missing; no silent random-head fallback.')
    config=dict(epochs=epochs,seed=seed,lr=lr,accum=accum,batch_size=2,split_sha=sha(root/'05_SPLITS/frozen.csv'),
        initializer=checkpoint_digest(old_gold),preprocessing='letterbox512_unpad',samples=[(r['image_id'],sha(r['image_path']),sha(r['mask_path'])) for r in rows])
    freeze(run/'training_protocol.json',config)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    processor=SegformerImageProcessor.from_pretrained(old_gold,do_resize=False,do_reduce_labels=False)
    model=SegformerForSemanticSegmentation.from_pretrained(old_gold).to('cuda')
    if model.config.num_labels!=4: raise ValueError('Gold initializer label schema mismatch')
    class SegData(Dataset):
        def __len__(self): return len(train_rows)
        def __getitem__(self,index):
            r=train_rows[index]; image=Image.open(r['image_path']).convert('RGB'); m=np.asarray(Image.open(r['mask_path'])).copy()
            if random.random()<.5: image=image.transpose(Image.Transpose.FLIP_LEFT_RIGHT); m=np.fliplr(m).copy()
            image,g=canvas(image); m=mask_canvas(m,g)
            return processor(images=image,return_tensors='pt')['pixel_values'][0],torch.from_numpy(m.astype(np.int64))
    loader=DataLoader(SegData(),batch_size=2,shuffle=True,num_workers=0)
    counts=np.zeros(4)
    for r in train_rows:
        m=np.asarray(Image.open(r['mask_path']))
        for c in range(4): counts[c]+=np.sum(m==c)
    weight=1/np.sqrt(np.maximum(counts,1)); weight/=weight.mean(); weight=torch.tensor(weight,dtype=torch.float32,device='cuda')
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01); scaler=torch.amp.GradScaler('cuda')
    history=[]; start=1; best=-1.; stale=0; updates=0; last=run/'last_state.pt'
    if last.is_file():
        st=torch.load(last,map_location='cpu',weights_only=False)
        model.load_state_dict(st['model']); opt.load_state_dict(st['opt']); scaler.load_state_dict(st['scaler'])
        start=st['epoch']+1; best=st['best']; stale=st['stale']; history=st['history']; updates=st['updates']
        random.setstate(st['python_rng']); np.random.set_state(st['numpy_rng']); torch.set_rng_state(st['torch_rng']); torch.cuda.set_rng_state_all(st['cuda_rng'])
        if stale>=6:
            print('This protocol already early-stopped; preserving the selected checkpoint.')
            return run/'best_checkpoint'
    parser=Parser(kind='universal'); parser.model=model; parser.processor=processor
    for epoch in range(start,epochs+1):
        model.train(); opt.zero_grad(set_to_none=True); losses=[]
        for i,(pv,gt) in enumerate(loader,1):
            pv,gt=pv.cuda(),gt.cuda()
            with torch.amp.autocast('cuda',dtype=torch.float16):
                logits=model(pixel_values=pv).logits
                logits=F.interpolate(logits,size=gt.shape[-2:],mode='bilinear',align_corners=False)
                loss=F.cross_entropy(logits.float(),gt,weight=weight,ignore_index=255)
            denominator=min(accum,len(loader)-((i-1)//accum)*accum)
            scaler.scale(loss/denominator).backward(); losses.append(float(loss))
            if i%accum==0 or i==len(loader):
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); updates+=1
        model.eval(); matrices={d:np.zeros((4,4),dtype=np.int64) for d in DOMAINS}
        for r in val_rows:
            image=Image.open(r['image_path']).convert('RGB'); gt=np.asarray(Image.open(r['mask_path']))
            matrices[r['domain']]+=confusion(parser.predict(image),gt)
        scores={d:summary(cm)['supported_foreground_miou'] for d,cm in matrices.items()}
        # Macro across domains prevents the adult subset from hiding kids/formal failure.
        score=float(np.mean([v for v in scores.values() if v is not None]))
        record=dict(epoch=epoch,train_loss=float(np.mean(losses)),val_domain_macro_foreground_miou=score,optimizer_updates=updates,**{d+'_val':v for d,v in scores.items()})
        history.append(record); print(json.dumps(record),flush=True)
        if score>best:
            best=score; stale=0; model.save_pretrained(run/'best_checkpoint'); processor.save_pretrained(run/'best_checkpoint')
        else: stale+=1
        tmp=last.with_suffix('.tmp'); torch.save(dict(epoch=epoch,best=best,stale=stale,updates=updates,history=history,model=model.state_dict(),opt=opt.state_dict(),scaler=scaler.state_dict(),
            python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),tmp); tmp.replace(last)
        write_csv(run/'learning_curve.csv',history)
        if stale>=6: break
    del parser,model,opt,scaler; gc.collect(); torch.cuda.empty_cache()
    return run/'best_checkpoint'

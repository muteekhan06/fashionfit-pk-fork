"""Optional LoRA on the RELEASED CatVTON attention weights, not generic SD.

Training references are human-mask cutouts from the target image. This is
pseudo-reference reconstruction training and must be disclosed as such.
"""
import gc
import json
import random
from pathlib import Path
import numpy as np
from PIL import Image
from .data import read_csv,write_csv,write_json,sha,freeze,require_domains
from .geometry import letterbox_image,pad_mask
from .protocol import build_mask

def train(root,updates=300,accum=4,seed=42):
    import torch
    import torch.nn.functional as F
    from diffusers import DDPMScheduler
    from peft import LoraConfig,get_peft_model
    from .catvton import CatVtonAdapter
    if not torch.cuda.is_available(): raise RuntimeError('Run on Colab GPU only')
    all_rows=read_csv(root/'05_SPLITS/frozen.csv'); require_domains(all_rows)
    rows=[r for r in all_rows if r['split']=='train']
    model=CatVtonAdapter(); model.load()  # loads original trained CatVTON attention
    pipe=model.pipe; pipe.vae.requires_grad_(False); pipe.unet.requires_grad_(False)
    targets=r'.*attn1\.(to_q|to_k|to_v|to_out\.0)$'
    if not any(__import__('re').fullmatch(targets,n) for n,_ in pipe.unet.named_modules()):
        raise ValueError('Expected CatVTON self-attention projections not found; refusing a different architecture')
    pipe.unet=get_peft_model(pipe.unet,LoraConfig(r=16,lora_alpha=16,target_modules=targets,lora_dropout=0.05))
    for p in pipe.unet.parameters():
        if p.requires_grad: p.data=p.data.float()
    pipe.unet.enable_gradient_checkpointing()
    optimizer=torch.optim.AdamW([p for p in pipe.unet.parameters() if p.requires_grad],lr=1e-5,weight_decay=.01)
    scaler=torch.amp.GradScaler('cuda')
    scheduler=DDPMScheduler.from_config(pipe.noise_scheduler.config)
    if scheduler.config.prediction_type!='epsilon': raise ValueError('This LoRA objective expects epsilon prediction; refusing a different scheduler.')
    counts={d:sum(r['domain']==d for r in rows) for d in {r['domain'] for r in rows}}
    prob=np.asarray([1/counts[r['domain']] for r in rows]); prob/=prob.sum()
    rng=np.random.RandomState(seed); schedule=rng.choice(len(rows),size=updates*accum,replace=True,p=prob).tolist()
    folder=root/'09_MODELS/genuine_catvton_lora'; folder.mkdir(parents=True,exist_ok=True)
    protocol=dict(author_code=model.CODE_REVISION,attention_checkpoint=model.HF_REVISION,base_revision=model.BASE_REVISION,
        vae_revision=model.VAE_REVISION,axis=-2,encoder_hidden_states=None,rank=16,target_modules=targets,
        optimizer_updates=updates,grad_accum=accum,seed=seed,lr=1e-5,training_reference='same-person visible-fabric pseudo cutout; reconstruction',
        split_hash=sha(root/'05_SPLITS/frozen.csv'),samples=[(r['image_id'],sha(r['image_path']),sha(r['mask_path'])) for r in rows],
        schedule=schedule)
    freeze(folder/'training_protocol.json',protocol)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    start=0; history=[]; state=folder/'last_state.pt'
    if state.exists():
        st=torch.load(state,map_location='cpu',weights_only=False)
        from peft import set_peft_model_state_dict
        set_peft_model_state_dict(pipe.unet,st['adapter']); optimizer.load_state_dict(st['optimizer']); scaler.load_state_dict(st['scaler'])
        start=st['updates']; history=st['history']; random.setstate(st['python_rng']); np.random.set_state(st['numpy_rng'])
        torch.set_rng_state(st['torch_rng']); torch.cuda.set_rng_state_all(st['cuda_rng'])
    def tensor(im):
        return torch.from_numpy(np.asarray(im).copy()).permute(2,0,1).unsqueeze(0).cuda().float()/127.5-1
    for update in range(start,updates):
        pipe.unet.train(); optimizer.zero_grad(set_to_none=True); losses=[]
        for micro in range(accum):
            r=rows[schedule[update*accum+micro]]; im=Image.open(r['image_path']).convert('RGB'); labels=np.asarray(Image.open(r['mask_path']))
            mode='full_outfit' if r['domain']=='wedding_formals' else 'upper_body'
            mask=build_mask(labels,mode)
            if not np.any(mask): raise ValueError('Empty reviewed training garment: '+r['image_id'])
            keep=np.isin(labels,[1,2] if mode=='full_outfit' else [1]); reference=Image.fromarray(np.where(keep[:,:,None],np.asarray(im),255).astype(np.uint8))
            person,geo=letterbox_image(im,(384,512),fill=(255,255,255)); ref,_=letterbox_image(reference,(384,512),fill=(255,255,255))
            mask=torch.from_numpy(pad_mask(mask,geo,fill=0).copy()).float()[None,None].cuda()/255
            image=tensor(person); garment=tensor(ref)
            with torch.no_grad():
                def encode(x): return pipe.vae.encode(x.to(pipe.weight_dtype)).latent_dist.sample()*pipe.vae.config.scaling_factor
                person_lat=encode(image); garment_lat=encode(garment); masked_lat=encode(image*(1-mask))
                mask_lat=F.interpolate(mask,size=person_lat.shape[-2:],mode='nearest')
                target=torch.cat([person_lat,garment_lat],dim=-2)
                condition=torch.cat([masked_lat,garment_lat],dim=-2)
                edit=torch.cat([mask_lat,torch.zeros_like(mask_lat)],dim=-2)
                noise=torch.randn_like(target); t=torch.randint(0,scheduler.config.num_train_timesteps,(1,),device='cuda')
                noisy=scheduler.add_noise(target,noise,t)
            with torch.amp.autocast('cuda',dtype=pipe.weight_dtype):
                prediction=pipe.unet(torch.cat([noisy,edit.to(noisy.dtype),condition],dim=1),t,encoder_hidden_states=None).sample
                h=person_lat.shape[-2]
                loss=F.mse_loss(prediction[:,:,:h,:].float(),noise[:,:,:h,:].float())
            scaler.scale(loss/accum).backward(); losses.append(float(loss))
        scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_([p for p in pipe.unet.parameters() if p.requires_grad],1.)
        scaler.step(optimizer); scaler.update()
        rec=dict(optimizer_update=update+1,mean_microbatch_loss=float(np.mean(losses))); history.append(rec); print(json.dumps(rec),flush=True)
        if (update+1)%50==0 or update+1==updates:
            pipe.unet.save_pretrained(folder/f'update_{update+1:04d}')
            from peft import get_peft_model_state_dict
            tmp=state.with_suffix('.tmp'); torch.save(dict(updates=update+1,history=history,adapter=get_peft_model_state_dict(pipe.unet),optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),
                python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),tmp); tmp.replace(state)
            write_csv(folder/'learning_curve.csv',history)
    del model,pipe,optimizer,scaler; gc.collect(); torch.cuda.empty_cache()
    print('Optional reconstruction LoRA saved. Compare fixed baseline vs adapted on held-out scenarios; training loss is not transfer accuracy.')

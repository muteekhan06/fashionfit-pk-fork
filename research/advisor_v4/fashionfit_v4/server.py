"""Token-protected Colab worker for adult/kids/bridal appearance transfer."""
import asyncio
import base64
import gc
import io
import os
import secrets
import time
import numpy as np
from PIL import Image,ImageOps
from .protocol import build_mask
from .segmentation import Parser,BASE,checkpoint_digest,overlay

def serve(root,default_parser='universal'):
    import torch
    import uvicorn
    from fastapi import FastAPI,UploadFile,File,Form,HTTPException,Header
    from fastapi.middleware.cors import CORSMiddleware
    from .catvton import CatVtonAdapter
    from .fashn import FashnVtonAdapter
    if not torch.cuda.is_available(): raise RuntimeError('Colab GPU required')
    universal=root/'09_MODELS/universal_b2/best_checkpoint'
    adult_gold=root.parent/'FashionFit_PK_FYP2_Research/02_SEGFORMER_4CLASS_RUNS/segformer_b2_4class_gold_v1/best_checkpoint'
    paths={'baseline':BASE,'gold':adult_gold,'universal':universal}
    if default_parser!='baseline' and not (paths[default_parser]/'config.json').is_file():
        raise FileNotFoundError(f'{default_parser} checkpoint missing. Train it first, or explicitly launch --parser baseline for pretrained-only testing.')
    token=os.environ.get('FF_SERVER_TOKEN','')
    if not token: raise RuntimeError('Set FF_SERVER_TOKEN in the Colab launch cell. No unauthenticated public GPU worker is started.')
    app=FastAPI(title='FashionFit advisor-scope GPU worker')
    app.add_middleware(CORSMiddleware,allow_origins=['*'],allow_methods=['GET','POST','OPTIONS'],allow_headers=['Authorization','Content-Type'])
    lock=asyncio.Lock()
    def authenticate(value):
        if not secrets.compare_digest(value or '', 'Bearer '+token): raise HTTPException(401,'Enter the GPU access key from your Colab session.')
    async def decode(upload):
        data=await upload.read(10*1024*1024+1)
        if len(data)>10*1024*1024: raise HTTPException(413,'Image must be at most 10 MB')
        try:
            im=Image.open(io.BytesIO(data))
            if im.width*im.height>12000000: raise HTTPException(413,'Image exceeds 12 megapixels; resize before uploading')
            im=ImageOps.exif_transpose(im).convert('RGB')
            return im
        except HTTPException: raise
        except Exception: raise HTTPException(400,'Upload a valid JPG, PNG or WebP image')
    def encode(image):
        b=io.BytesIO(); image.convert('RGB').save(b,format='PNG'); return 'data:image/png;base64,'+base64.b64encode(b.getvalue()).decode()
    @app.get('/health')
    def health():
        return dict(status='ok',mode='colab_gpu_live',auth_required=True,parser=default_parser,
            universal_ready=(universal/'config.json').exists(),gpu=torch.cuda.get_device_name(0),
            modes=['upper_body','full_outfit','flared_lehenga'],cross_age='appearance transfer, not physical sizing')
    @app.post('/segment')
    async def segment(image:UploadFile=File(...),seg_variant:str=Form('adapted'),authorization:str=Header(default='')):
        authenticate(authorization)
        async with lock:
            im=await decode(image); kind=default_parser if seg_variant=='adapted' else 'baseline'
            parser=Parser(paths[kind],kind); t=time.perf_counter()
            try:
                parser.load(); labels=parser.predict(im); rgb=np.asarray(im)
                return dict(model_id=kind,overlay_image=encode(overlay(im,labels)),kurta_cutout_image=encode(Image.fromarray(np.where((labels==1)[:,:,None],rgb,255).astype(np.uint8))),
                    class_coverage_pct={n:round(float(np.mean(labels==i))*100,2) for i,n in enumerate(['other','kurta_kameez','bottom','dupatta'])},seconds=time.perf_counter()-t)
            finally: del parser; gc.collect(); torch.cuda.empty_cache()
    @app.post('/vton')
    async def vton(person_image:UploadFile=File(...),garment_image:UploadFile=File(...),model_id:str=Form('catvton'),
            category:str=Form('tops'),garment_photo_type:str=Form('flat-lay'),seed:int=Form(42),tryon_mode:str=Form('upper_body'),
            authorization:str=Header(default='')):
        authenticate(authorization)
        if model_id not in {'catvton','fashn_vton_1_5'}: raise HTTPException(400,'Unsupported model')
        if tryon_mode not in {'upper_body','full_outfit','flared_lehenga'}: raise HTTPException(400,'Unsupported outfit mode')
        async with lock:
            person=await decode(person_image); garment=await decode(garment_image)
            if model_id=='catvton':
                parser=Parser(paths[default_parser],default_parser)
                try: parser.load(); labels=parser.predict(person); mask=Image.fromarray(build_mask(labels,tryon_mode))
                finally: del parser; gc.collect(); torch.cuda.empty_cache()
                adapter=CatVtonAdapter()
            else:
                adapter=FashnVtonAdapter()
            try:
                adapter.load()
                if model_id=='catvton': result=adapter.run_tryon(person,garment,mask,seed=seed)
                else: result=adapter.run_tryon(person,garment,category='tops' if tryon_mode=='upper_body' else 'one-pieces',garment_photo_type=garment_photo_type,seed=seed)
                return dict(model_id=model_id,parser_id=default_parser,tryon_mode=tryon_mode,result_image=encode(result['image']),
                    seconds=result['seconds'],peak_vram_mb=result['peak_vram_mb'],seed=seed,
                    warnings=['Visual appearance preview only. Existing dupatta is protected; unseen source fabric is unknown.'],filtered=result.get('filtered',False))
            finally: del adapter; gc.collect(); torch.cuda.empty_cache()
    uvicorn.run(app,host='127.0.0.1',port=8000,log_level='warning')

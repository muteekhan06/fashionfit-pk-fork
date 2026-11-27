"""Build small, source-linked Colab notebooks; never download images locally."""
import hashlib
import json
import textwrap
import zipfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
OUT=HERE/'deliverables'
NAME='FashionFit_PK_Advisor_V4_2026-11-26'

def md(s): return dict(cell_type='markdown',metadata={},source=textwrap.dedent(s).strip().splitlines(True))
def code(s):
    if 'SHOW' in globals() and s.startswith(SHOW): s=SHOW+textwrap.dedent(s[len(SHOW):])
    return dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=textwrap.dedent(s).strip().splitlines(True))

BOOT='''
from google.colab import drive
drive.mount('/content/drive')
from pathlib import Path
import os, sys, json, hashlib, zipfile, subprocess
ROOT=Path('/content/drive/MyDrive/FashionFit_PK_Advisor_V4_2026-11-26')
CODE=Path('/content/fashionfit_advisor_v4_code')
archive=ROOT/'07_CODE/FashionFit_Advisor_V4_Code.zip'
EXPECTED='__CODE_SHA__'
assert hashlib.sha256(archive.read_bytes()).hexdigest()==EXPECTED, 'Code ZIP changed; use a matching notebook/package version.'
CODE.mkdir(exist_ok=True)
with zipfile.ZipFile(archive) as z:
    for member in z.infolist():
        target=(CODE/member.filename).resolve()
        if not target.is_relative_to(CODE.resolve()): raise ValueError('Unsafe ZIP path')
    z.extractall(CODE)
os.environ['PYTHONPATH']=str(CODE)
os.environ['MPLBACKEND']='Agg'
sys.path.insert(0,str(CODE))
LOGS=ROOT/'10_RUNS/execution_logs'; LOGS.mkdir(parents=True,exist_ok=True)
def checked(command, name='execution.log'):
    command=list(map(str,command)); print('+', ' '.join(command),flush=True)
    with (LOGS/name).open('a',encoding='utf-8') as log:
        with subprocess.Popen(command,cwd=CODE,env=os.environ.copy(),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as p:
            for line in p.stdout: print(line,end='',flush=True); log.write(line); log.flush()
            status=p.wait()
    if status: raise RuntimeError(f'Exit {status}; see {LOGS/name}')
def study(action,*args):
    checked([PY,'-m','fashionfit_v4',action,'--root',ROOT,*args],action+'.log')
PY=sys.executable
print('Code verified. Existing datasets are read in place; GPU work is not run on your computer.')
'''

CPU='''
checked([sys.executable,'-m','pip','install','--quiet','scikit-learn==1.6.1','pycocotools==2.0.11'], 'cpu_setup.log')
checked([PY,'-m','unittest','discover','-s','tests','-v'],'cpu_contracts.log')
'''

GPU='''
# Fresh Python 3.11 environment avoids changing Colab's host Python packages.
assert subprocess.run(['nvidia-smi'],capture_output=True).returncode==0, 'Select Runtime > Change runtime type > GPU, then reconnect.'
checked([sys.executable,'-m','pip','install','--quiet','uv==0.8.22'],'uv_setup.log')
RUNTIME=Path('/content/fashionfit_advisor_v4_runtime')
PY=RUNTIME/'bin/python'
if not PY.exists(): checked([sys.executable,'-m','uv','venv','--python','3.11','--seed',RUNTIME],'venv.log')
checked([sys.executable,'-m','uv','pip','install','--python',PY,'torch==2.6.0','torchvision==0.21.0','--index-url','https://download.pytorch.org/whl/cu124'],'torch_setup.log')
checked([sys.executable,'-m','uv','pip','install','--python',PY,'-r',CODE/'requirements_gpu.txt'],'gpu_setup.log')
checked([sys.executable,'-m','uv','pip','install','--python',PY,'--no-deps','git+https://github.com/fashn-AI/fashn-vton-1.5.git@7c0f10af3f91ad4048fe9729c470a13ef905d25a'],'fashn_setup.log')
checked([PY,'-m','pip','check'],'dependency_check.log')
checked([PY,'-c',"import torch; print(torch.__version__,torch.cuda.get_device_name(0)); assert torch.cuda.is_available()"],'gpu_check.log')
# Optional: add HF_TOKEN in Colab Secrets if an upstream repository requires it.
try:
    from google.colab import userdata
    token=userdata.get('HF_TOKEN')
    if token: os.environ['HF_TOKEN']=token
except Exception: pass
'''

SHOW='''
from IPython.display import display
import pandas as pd
from PIL import Image
'''

AUDIT_RUNNER='''
from pathlib import Path
import sys,time,threading
from fashionfit_v4 import data

root,drive=map(Path,sys.argv[1:3])
print('[audit] Loading source manifests from Google Drive...',flush=True)
manifests=[drive/'FashionFit_PK_FYP2_Research/01_PK_VTON_DATASET/pk_vton_manifest.csv',
    drive/'FashionFit_PK_V3_Kids_Formal_Extension/01_KIDS_AND_FORMAL_DATA/v3_kids_formal_manifest.csv']
total=sum(len(data.read_csv(p)) for p in manifests)
print(f'[audit] {total} source images. Reading Drive files can be slow; no GPU is needed.',flush=True)
original_sha=data.sha
state={'completed':0,'current':'waiting for first image','phase':'hashing source images'}
stop=threading.Event(); started=time.monotonic()
def heartbeat():
    while not stop.wait(20):
        print(f"[audit heartbeat] {state['completed']}/{total} hashes completed; phase={state['phase']}; elapsed={time.monotonic()-started:.0f}s; current={state['current']}",flush=True)
def progress_sha(path):
    state['current']=str(path)
    print(f"[audit {state['completed']+1}/{total}] Reading {path}",flush=True)
    t=time.monotonic(); digest=original_sha(path)
    state['completed']+=1
    print(f"[audit {state['completed']}/{total}] Hash OK ({time.monotonic()-t:.1f}s)",flush=True)
    if state['completed']==total:state['phase']='checking splits and writing metadata'
    return digest
threading.Thread(target=heartbeat,daemon=True).start()
data.sha=progress_sha
try:
    data.build_inventory(root,drive)
    print(f"[audit] COMPLETE: {state['completed']}/{total} source hashes; elapsed={time.monotonic()-started:.1f}s",flush=True)
finally:
    stop.set();data.sha=original_sha
'''

def audit_progress_cell():
    return "# Same integrity checks, with unbuffered progress and a slow-read heartbeat.\n"+\
        'audit_runner = CODE / "audit_with_progress.py"\n'+\
        'audit_runner.write_text('+repr(textwrap.dedent(AUDIT_RUNNER).strip())+', encoding="utf-8")\n'+\
        'checked([PY, "-u", audit_runner, ROOT, ROOT.parent], "audit_progress.log")'

IMPORT_RUNNER='''
from pathlib import Path
import sys,time,threading,json,zipfile
from fashionfit_v4 import data

root,drive=map(Path,sys.argv[1:3])
state={'archive':'loading inventory','total':0,'completed':0,'all_completed':0,'current':'','phase':'starting import'}
stop=threading.Event();started=time.monotonic()
original_import,original_match,original_rasterize,original_sha=data.import_coco,data.match_image,data.rasterize,data.sha
print('[import] Starting reviewed COCO import. This is CPU work, not model training.',flush=True)
def heartbeat():
    while not stop.wait(20):
        print(f"[import heartbeat] {state['archive']}: {state['completed']}/{state['total']} saved; total={state['all_completed']}; phase={state['phase']}; current={state['current']}; elapsed={time.monotonic()-started:.0f}s",flush=True)
def tracked_import(root,zip_path,inventory,reviews,historical=False):
    state.update(archive=Path(zip_path).name,total=0,completed=0,current='',phase='opening archive and reading COCO metadata')
    print(f'[import] Opening {zip_path}',flush=True)
    with zipfile.ZipFile(zip_path) as z:
        state['total']=sum(len(json.loads(z.read(n))['images']) for n in z.namelist() if n.endswith('_annotations.coco.json'))
    print(f"[import] {state['archive']}: {state['total']} images; validating labels, then decoding and saving original-size images/masks.",flush=True)
    result=original_import(root,zip_path,inventory,reviews,historical=historical)
    state['phase']='checking input/split metadata'
    print(f"[import] Archive complete: {len(result)} reviewed images.",flush=True)
    return result
def tracked_match(filename,rows):
    state.update(current=str(filename),phase='matching identity, checking review and decoding image')
    print(f"[import {state['completed']+1}/{state['total']}] {filename}",flush=True)
    return original_match(filename,rows)
def tracked_rasterize(*args,**kwargs):
    state['phase']='decoding/rasterizing visible-fabric masks'
    result=original_rasterize(*args,**kwargs)
    state['phase']='writing original-size image and mask PNG files to Drive'
    return result
def tracked_sha(path):
    state['phase']='hashing the saved mask'
    result=original_sha(path)
    if Path(path).parent.name=='reviewed_masks':
        state['completed']+=1;state['all_completed']+=1
        print(f"[import {state['completed']}/{state['total']}] Saved image + mask; mask hash OK.",flush=True)
    return result
threading.Thread(target=heartbeat,daemon=True).start()
data.import_coco,data.match_image,data.rasterize,data.sha=tracked_import,tracked_match,tracked_rasterize,tracked_sha
try:
    from fashionfit_v4.__main__ import main
    sys.argv=[sys.argv[0],'import','--root',str(root),'--drive',str(drive)]
    main()
    print(f"[import] COMPLETE: {state['all_completed']} images imported; frozen split checks passed; elapsed={time.monotonic()-started:.1f}s",flush=True)
finally:
    stop.set()
    data.import_coco,data.match_image,data.rasterize,data.sha=original_import,original_match,original_rasterize,original_sha
'''

def import_progress_cell():
    return "# Same review/split gates, with unbuffered per-image progress.\n"+\
        'import_runner = CODE / "import_with_progress.py"\n'+\
        'import_runner.write_text('+repr(textwrap.dedent(IMPORT_RUNNER).strip())+', encoding="utf-8")\n'+\
        'checked([PY, "-u", import_runner, ROOT, ROOT.parent], "import_progress.log")'

def notebook(name,title,cells,gpu=False):
    data=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3'),language_info=dict(name='python'),colab=dict(name=name),**({'accelerator':'GPU'} if gpu else {})),
        cells=[md('# '+title+'\n\n26 November 2026. Separate advisor-required extension. Existing research folders are preserved.\n\nThis notebook has been syntax-checked locally; GPU execution and model quality must be verified in Colab.'),code(BOOT.replace('__CODE_SHA__',CODE_SHA)),code(GPU if gpu else CPU),*cells])
    (OUT/'08_NOTEBOOKS'/name).write_text(json.dumps(data,indent=1),encoding='utf-8')

def build():
    global CODE_SHA
    for p in ['00_START_HERE','07_CODE','08_NOTEBOOKS']: (OUT/p).mkdir(parents=True,exist_ok=True)
    archive=OUT/'07_CODE/FashionFit_Advisor_V4_Code.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for folder in ['fashionfit_v4','tests']:
            for p in sorted((HERE/folder).glob('*.py')):
                if p.name not in {'test_package.py','test_server_contract.py','test_audit_progress.py','test_import_progress.py'}: z.write(p,p.relative_to(HERE).as_posix())
        z.write(HERE/'requirements_gpu.txt','requirements_gpu.txt')
    CODE_SHA=hashlib.sha256(archive.read_bytes()).hexdigest()
    notebook('00_Audit_and_Prepare.ipynb','00 — Audit source images and prepare the annotation plan',[
        md('Run on a CPU runtime. Requires the existing adult and V3 dataset folders in MyDrive. The audit hashes images and preserves the historical adult split. It reuses the existing 100-image Roboflow job; do not upload that packet again.'),
        code(audit_progress_cell()),code(SHOW+"\ndisplay(pd.read_csv(ROOT/'03_METADATA/inventory.csv').groupby(['domain','split']).size().rename('images'))\ndisplay(pd.read_csv(ROOT/'04_ANNOTATION/annotation_plan.csv').groupby(['domain','split']).size().rename('planned_reviews'))"),
        md('Next: manually correct the masks in the existing FashionFit-PK-V3-Kids-Formal Roboflow job. Export original, approved images as COCO Segmentation with no resizing or augmentation. Put the ZIP in `04_ANNOTATION/incoming/V3_REVIEWED.coco.zip`. Follow ANNOTATION_GUIDE.txt. Zero new masks are assumed reviewed until you actually review them.')])
    notebook('01_Import_Reviewed_Labels_Freeze.ipynb','01 — Import genuine reviewed masks and freeze splits',[
        md('Complete `04_ANNOTATION/reviewed_images.csv` from the template. Exact fields: image_id, reviewer_id, reviewed_at (YYYY-MM-DD), review_status=human_reviewed, notes. Only list images you genuinely inspected and corrected. The COCO export must contain exactly reviewed originals, not unreviewed or augmented examples.'),
        code(import_progress_cell()),
        code('''
        from fashionfit_v4.data import read_csv,write_csv
        rows=read_csv(ROOT/'05_SPLITS/frozen.csv')
        path=ROOT/'04_ANNOTATION/garment_attributes.csv'
        if not path.exists():
            write_csv(path,[dict(image_id=r['image_id'],domain=r['domain'],age_group='unknown',single_person='unknown',garment_type='unknown',case_eligible='unknown',notes='') for r in rows if r['split']=='test'])
        print('Inspect the held-out source/recipient images and complete:',path)
        print('age_group: adult / child (catalog cohort); single_person: true / false; garment_type: kurta_suit / lehenga_choli / gown / other; case_eligible: true / false.')
        '''),
        md('Before the next cell: fill garment_attributes.csv after viewing each proposed test image. Only single_person=true with an assessed catalog age cohort and case_eligible=true is eligible. Case eligibility is separate from person count: mark cropped, seated, unsuitable-view and out-of-scope controls false without changing their true person count or cohort. Catalog cohorts do not establish chronological ages. Mark actual separate lehenga + choli as lehenga_choli; a long single-piece gown or formal kameez with trousers is not a lehenga. Never alter the frozen split to improve scores.'),
        code("study('cases')\n"+SHOW+"\ndisplay(pd.read_csv(ROOT/'05_SPLITS/cases.csv'))\nprint((ROOT/'05_SPLITS/pending_scenarios.json').read_text())\nfor p in sorted((ROOT/'05_SPLITS/case_review').glob('*.jpg')):\n    with Image.open(p) as im: display(im.copy())"),
        md('Review every source→recipient pair above before generation. Up to four cases per mandatory scenario (24 total) are planned. Missing real lehenga references or age-verified recipients remain pending, not successful. Cases may be rebuilt before any generation protocol exists; afterward use a new study version.')])
    notebook('02_Train_and_Evaluate_Universal_Parser.ipynb','02 — Train a three-domain SegFormer-B2 and evaluate held-out masks',[
        md('GPU required. Uses the existing adult Gold four-class weights as initializer, with reviewed adult/kids/formal train examples. Validation chooses the checkpoint; held-out test is not used for selection. The minimum import gate is an engineering check, not evidence that a small dataset is sufficient.'),
        code("study('train','--epochs','25')"),
        md('Evaluate pretrained clothes B2, historical adult Gold B2, and the newly adapted B2 on the same frozen test. The Gold comparison includes its historical stretch preprocessing; it is a descriptive system comparison. Pretrained 18-class versus four-class adaptation also changes label head and training. Do not call either an isolated single-factor fine-tuning result.'),
        code("for parser in ['baseline','gold','universal']:\n    study('evaluate','--parser',parser,'--split','test')"),
        code(SHOW+'''
        for parser in ['baseline','gold','universal']:
            folder=ROOT/'10_RUNS'/f'{parser}_test'
            data=json.loads((folder/'metrics.json').read_text())
            display(pd.DataFrame([dict(domain=k,N=v['N'],foreground_miou=v['supported_foreground_miou'],pixel_accuracy=v['pixel_accuracy']) for k,v in data.items()]))
            display(pd.read_csv(folder/'per_class.csv'))
            for p in sorted(folder.glob('*_confusion_normalized.png')):
                with Image.open(p) as im: display(im.copy())
            for p in sorted((folder/'overlays').glob('*.jpg')):
                with Image.open(p) as im: display(im.copy())
        curve=ROOT/'09_MODELS/universal_b2/learning_curve.csv'
        if curve.exists(): display(pd.read_csv(curve))
        '''),
        md('Report per-domain N, per-class IoU/Dice and dupatta support. An unsupported class has no detection-ability evidence. Frozen SKU families and exact hashes prevent those leakage routes; catalog-person overlap and unseen design-family duplicates can still remain. No physical fit claim.')],gpu=True)
    notebook('03_SOTA_Kids_Bridal_CrossAge.ipynb','03 — Genuine CatVTON and FASHN across all required scenarios',[
        md('GPU required. First inspect the frozen cases from 01. Source references are manually masked visible-fabric cutouts, not clean standalone product photographs; occluded embroidery is unknown. This study tests appearance transfer, not real clothing size. FASHN uses internal mask-free processing; its result is never labeled an external mask adaptation.'),
        code("study('vton','--model','catvton','--parser','baseline')"),
        code("study('vton','--model','fashn_vton_1_5','--parser','baseline')"),
        code("study('vton','--model','catvton','--parser','universal')"),
        code(SHOW+'''
        for folder in sorted((ROOT/'10_RUNS').glob('benchmark_*')):
            p=folder/'outputs.csv'
            if p.exists():
                df=pd.read_csv(p); display(df.groupby(['scenario','model_id','condition','status']).size().rename('outputs'))
                display(df[['case_id','scenario','status','seconds','peak_vram_mb']])
                for row in df[df.status=='succeeded'].itertuples():
                    with Image.open(row.output_path) as im: display(im.copy())
        '''),
        md('Same seed, recipient, source and source-mask reference are retained across CatVTON parser conditions. Failures are saved with the actual error; rerun after fixing the cause. Successful outputs resume by protocol and SHA256. Model downloads can take time; this is not a promise that every GPU tier fits every model.')],gpu=True)
    notebook('04_Mask_Ablation.ipynb','04 — Controlled baseline, adapted and manual target-mask comparison',[
        md('GPU required. One fixed case per each of six mandatory scenarios × three masks = 18 planned outputs. Same true CatVTON weights, source reference, seed and inference settings; only the target-mask condition changes. Manual labels are visible-region ground truth, not a guarantee of a perfect edit region. The fixed mode-specific expansion policy is identical across conditions.'),
        code("study('ablation','--model','catvton')"),
        code(SHOW+"\np=ROOT/'10_RUNS/mask_ablation_catvton/outputs.csv'\ndisplay(pd.read_csv(p))\nfor row in pd.read_csv(p).query(\"status == 'succeeded'\").itertuples():\n    print(row.case_id,row.condition)\n    with Image.open(row.output_path) as im: display(im.copy())"),
        md('Assess whether mask improvement actually improves try-on. Better segmentation IoU alone does not establish better try-on. Keep failures and negative results in the conclusion.')],gpu=True)
    notebook('05_Blind_Review_and_Report.ipynb','05 — Independent review packets and evidence-based conclusion',[
        md('CPU runtime. Finish all intended VTON arms, including optional LoRA, before creating the blinded packet. Once created, its output list is locked. For later extra experiments use a new study/review version. No scores are prefilled.'),
        code("study('review')"),
        md('Download `11_REPORTS/blind_v1/REVIEW_mutee.zip` and `REVIEW_abdullah.zip`. Each reviewer independently views its neutral triptychs and fills only their CSV. Do not open PRIVATE_KEY.csv until both finish. Re-upload CSVs into the same blind_v1 folder, then rerun the next cell. Score 1–5; major_artifact=true/false; actual review date. This is a new experiment, so old R2 ratings cannot be copied to it.'),
        code("study('review')\n"+SHOW+"\ndisplay(pd.read_csv(ROOT/'11_REPORTS/blind_v1/per_scenario_results.csv'))\nprint((ROOT/'11_REPORTS/blind_v1/CONCLUSION.txt').read_text())"),
        code('''
        from fashionfit_v4.reporting import export
        export(ROOT)
        '''),
        md('Acceptance requires both reviewers to score all four criteria ≥4 with no major artifact. It is a defined human acceptance measure, not percentage try-on accuracy. Unsupported domains, missing scenarios, failed outputs, unknown identities, pseudo-reference limitations and incomplete reviews must be disclosed.')])
    notebook('06_Live_GPU_Server.ipynb','06 — Connect the separate front end to a live protected Colab worker',[
        md('GPU required. Keep this runtime open for the live demo. Use the local advisor-extension front end; the public deployed site is unchanged. This worker offers coverage choices and actual live health, not a claimed measured success rate.'),
        code('''
        import secrets,getpass,time,urllib.request
        PARSER='universal'  # 'baseline' explicitly permits a pretrained-only smoke test; never a fallback.
        access_key=getpass.getpass('Enter a private GPU access key (leave blank to generate one): ') or secrets.token_urlsafe(24)
        env=os.environ.copy(); env['FF_SERVER_TOKEN']=access_key
        server_log=(LOGS/'live_server.log').open('a')
        SERVER=subprocess.Popen(list(map(str,[PY,'-m','fashionfit_v4','serve','--root',ROOT,'--parser',PARSER])),cwd=CODE,env=env,stdout=server_log,stderr=subprocess.STDOUT)
        for _ in range(60):
            if SERVER.poll() is not None: raise RuntimeError('Worker exited; inspect live_server.log. No tunnel started.')
            try:
                with urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=2) as response: print(response.read().decode())
                break
            except Exception: time.sleep(1)
        else: raise RuntimeError('Worker did not become healthy; inspect live_server.log.')
        '''),
        md('Cloudflare Quick Tunnel is temporary and for demos. It changes URL on restart. Only the GPU worker is exposed, with bearer authorization on image endpoints. The key is held in notebook and front-end memory; do not put it in Drive, screenshots, Git or shared reports. Enter the same key in the Studio connection panel.'),
        code('''
        import re
        tunnel_binary=Path('/content/cloudflared')
        if not tunnel_binary.exists():
            url='https://github.com/cloudflare/cloudflared/releases/download/2026.11.1/cloudflared-linux-amd64'
            urllib.request.urlretrieve(url,tunnel_binary); tunnel_binary.chmod(0o755)
        tunnel_log_path=Path('/content/fashionfit_tunnel.log')
        tunnel_log=tunnel_log_path.open('w')
        TUNNEL=subprocess.Popen([str(tunnel_binary),'tunnel','--url','http://127.0.0.1:8000'],stdout=tunnel_log,stderr=subprocess.STDOUT)
        for _ in range(45):
            content=tunnel_log_path.read_text()
            urls=re.findall(r'https://[a-z0-9-]+[.]trycloudflare[.]com',content)
            if urls: print('Studio server URL:',urls[-1]); break
            if TUNNEL.poll() is not None: raise RuntimeError('Tunnel exited. Inspect /content/fashionfit_tunnel.log')
            time.sleep(1)
        else: raise RuntimeError('No tunnel URL yet. Inspect tunnel log.')
        print('Copy the access key privately to the Studio GPU access key field:')
        display(__import__('IPython').display.HTML('<details><summary>Reveal this session key privately</summary><code>'+access_key+'</code></details>'))
        '''),
        md('Stop both processes when the demo ends. The first image request loads model weights and may take minutes. The front end never runs the model on your laptop.'),
        code("# Run only when finished with the demo.\n# TUNNEL.terminate(); SERVER.terminate()")],gpu=True)
    notebook('07_Genuine_CatVTON_LoRA.ipynb','07 — Genuine CatVTON adaptation and held-out comparison',[
        md('GPU training arm. Loads the author’s released CatVTON attention before applying rank-16 LoRA to self-attention projections. This replaces the earlier generic-inpainting experiment as the valid CatVTON adaptation path. It is custom adaptation of the released model, not a reproduction of the authors’ unpublished training recipe. Uses reviewed TRAIN only; reference is a same-image masked cutout, so disclose reconstruction supervision and domain gap. A short run can overfit; improvement is not assumed.'),
        code("study('lora','--updates','300')"),
        md('The final 300-update checkpoint is fixed in advance for this pilot. Do not choose one by test score. Compare the new adapter with the no-LoRA universal-mask run on the same held-out cases, then include both in independent review. If tuning update count, start a new protocol and use validation cases.'),
        code("study('vton','--model','catvton','--parser','universal','--checkpoint',ROOT/'09_MODELS/genuine_catvton_lora/update_0300')"),
        code(SHOW+"\ndisplay(pd.read_csv(ROOT/'09_MODELS/genuine_catvton_lora/learning_curve.csv'))"),
        md('After this arm finishes, run notebook 05. Training loss alone is not evidence of garment transfer, better age handling, embroidery preservation or improved sizing.')],gpu=True)
    (OUT/'07_CODE/CODE_SHA256.txt').write_text(CODE_SHA+'  FashionFit_Advisor_V4_Code.zip\n',encoding='utf-8')
    for name in ['RUN_ORDER.txt','ANNOTATION_GUIDE.txt','ARCHITECTURE_AND_LIMITATIONS.txt','OFFICIAL_SOURCES.txt']:
        (OUT/'00_START_HERE'/name).write_text((HERE/name).read_text(encoding='utf-8'),encoding='utf-8')
    receipt=dict(package=NAME,code_sha256=CODE_SHA,gpu_execution='not_executed_locally',human_review='pending_actual_Roboflow_corrections',
        files={str(p.relative_to(OUT)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='PACKAGE_RECEIPT.json'})
    (OUT/'PACKAGE_RECEIPT.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    with zipfile.ZipFile(HERE/(NAME+'_Ready.zip'),'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file(): z.write(p,NAME+'/'+p.relative_to(OUT).as_posix())
    print('Built',len(list((OUT/'08_NOTEBOOKS').glob('*.ipynb'))),'notebooks. Code SHA256:',CODE_SHA)

if __name__=='__main__': build()

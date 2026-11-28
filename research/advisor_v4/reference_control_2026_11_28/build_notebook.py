"""Self-contained follow-up notebook; no changes to the original eight notebooks."""
import ast
import hashlib
import json
import sys
import textwrap
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from build_package import BOOT,GPU,md,code,SHOW

def build():
    digest=(HERE.parent/'deliverables/07_CODE/CODE_SHA256.txt').read_text().split()[0]
    source=(HERE/'run_reference_control.py').read_text(encoding='utf-8')
    ast.parse(source)
    gpu_setup=GPU.replace("assert subprocess.run(['nvidia-smi'],capture_output=True).returncode==0, 'Select Runtime > Change runtime type > GPU, then reconnect.'", "import shutil\nif shutil.which('nvidia-smi') is None:\n    raise RuntimeError('No GPU visible. Select Runtime > Change runtime type > T4 GPU > Save, then rerun setup.')\nchecked(['nvidia-smi'], '03B_gpu_presence.log')")
    cells=[md('''
    # 03B — Reference input control: original model photo versus pseudo cutout
    28 November 2026. Colab GPU only. Existing Notebook 03 outputs remain untouched.

    **Why this test:** some cutout-based results copy white occlusion gaps into the
    clothing. The official FASHN workflow supports an original model-worn garment
    photo with `garment_photo_type="model"`. We test whether that strategy helps.
    This changes reference preparation and its associated intended processing;
    it does not isolate either change alone and does not guarantee improvement.

    This notebook was CPU-tested for planning, integrity gates and syntax.
    The new GPU control has not been executed by the assistant.
    '''),code(BOOT.replace('__CODE_SHA__',digest)),code(gpu_setup),md('''
    ## Configure the pilot
    Default `SMOKE_ONLY=True` runs **C001 and C005 only**: a hand-occluded reference
    and a cleaner reference. Based on the previous run, allow roughly 13 minutes
    of generation plus setup/download time on similar hardware; actual time varies.

    Inspect the two paired galleries before doing more. If useful, set
    `SMOKE_ONLY=False` and rerun the configuration and generation cells to resume
    the prespecified eight cases. The first two verified successes are reused.
    Keep the same GPU type to preserve the frozen hardware/precision protocol.

    Eight diagnostic cases: C001, C005, C006, C008, C009, C013, C017, C018.
    They were selected after inspecting the original results, so this is a
    diagnostic follow-up, not a new unbiased benchmark. It does not add adult
    lehenga/full-bridal coverage. No new manual annotation is needed.
    '''),code('SMOKE_ONLY = True\nCONTROL = CODE / "run_reference_control.py"\nCONTROL.write_text('+repr(source)+', encoding="utf-8")\nprint("Run mode:", "2-case smoke test" if SMOKE_ONLY else "8-case diagnostic, with resume")'),
        md('## Verify the fixed pairs and unchanged source/recipient pixels — no inference'),
        code("checked([PY, CONTROL, '--root', ROOT, '--dry-run'], '03B_reference_input_plan.log')"),
        md('''
        ## Run the GPU control
        Uses the same FASHN author source/weights, category, seed, guidance and
        steps as the original run. Source is the original reviewed donor photograph;
        recipient is unchanged. Results go to a new, separate run folder:
        `10_RUNS/reference_strategy_fashn_modelphoto_v1/`.
        Do not judge only color: inspect pattern, neckline, sleeves, garment length,
        old-clothing remnants, white-gap artifacts, recipient face/pose and coverage.
        '''),
        code("checked([PY, '-u', CONTROL, '--root', ROOT, '--limit', '2' if SMOKE_ONLY else '8'], '03B_reference_input_generation.log')"),
        code(SHOW+'''
        folder=ROOT/'10_RUNS/reference_strategy_fashn_modelphoto_v1'
        print((folder/'STATUS.json').read_text())
        if (folder/'outputs.csv').is_file(): display(pd.read_csv(folder/'outputs.csv'))
        for path in sorted((folder/'galleries').glob('*.jpg')):
            with Image.open(path) as image: display(image.copy())
        '''),
        md('''
        ## After the first two results
        Share the saved paired galleries before committing GPU time to the other
        six. Do not claim the new workflow works until its outputs are inspected.
        Do not run LoRA training merely to compensate for a poor reference format.

        Keep Notebook 05's blinded packet unlocked until the intended diagnostic
        runs finish. If a blinded packet already exists, create a separately
        versioned review study rather than overwriting completed ratings.
        AI notes are not human ratings. Mutee and Abdullah must score independently.

        Official pinned example:
        https://github.com/fashn-AI/fashn-vton-1.5/blob/7c0f10af3f91ad4048fe9729c470a13ef905d25a/examples/basic_inference.py
        Official pipeline:
        https://github.com/fashn-AI/fashn-vton-1.5/blob/7c0f10af3f91ad4048fe9729c470a13ef905d25a/src/fashn_vton/pipeline.py
        ''')]
    for c in cells:
        if c['cell_type']=='code':ast.parse(''.join(c['source']))
    name='03B_Reference_Input_Control_2026-11-28.ipynb'
    document=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3'),language_info=dict(name='python'),accelerator='GPU',colab=dict(name=name)),cells=cells)
    path=HERE/name;path.write_text(json.dumps(document,indent=1),encoding='utf-8')
    print('Notebook built and syntax-checked; core code ZIP unchanged:',digest)
    print('Notebook SHA256:',hashlib.sha256(path.read_bytes()).hexdigest())
    return path

if __name__=='__main__':build()

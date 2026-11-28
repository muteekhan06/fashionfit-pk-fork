"""Add two isolated follow-up notebooks; preserve original code ZIP and notebooks."""
import ast
import hashlib
import json
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from build_package import BOOT,GPU,SHOW,md,code

def payload(names):
    s=''
    for name in names:
        text=(HERE/name).read_text(encoding='utf-8');ast.parse(text)
        s+=f'(CODE / {name!r}).write_text({text!r}, encoding="utf-8")\n'
    return s

def save(name,cells,gpu=False):
    for c in cells:
        if c['cell_type']=='code':ast.parse(''.join(c['source']))
    doc=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3'),language_info=dict(name='python'),colab=dict(name=name)))
    if gpu:doc['metadata']['accelerator']='GPU'
    doc['cells']=cells;p=HERE/name;p.write_text(json.dumps(doc,indent=1),encoding='utf-8')
    print(name,hashlib.sha256(p.read_bytes()).hexdigest())

def build():
    digest=(HERE.parent/'deliverables/07_CODE/CODE_SHA256.txt').read_text().split()[0]
    boot=BOOT.replace('__CODE_SHA__',digest)
    gpu=GPU.replace("assert subprocess.run(['nvidia-smi'],capture_output=True).returncode==0, 'Select Runtime > Change runtime type > GPU, then reconnect.'", "import shutil\nif shutil.which('nvidia-smi') is None:\n    raise RuntimeError('Select Runtime > Change runtime type > T4 GPU > Save, then rerun setup.')\nchecked(['nvidia-smi'], '03C_gpu_presence.log')")
    sources=payload(['reference_control_base.py','run_full_reference.py','review_full_comparison.py'])
    save('03C_Full20_Model_Photo_Comparison_2026-11-28.ipynb',[
        md('''
        # 03C — Complete the 20-case original-photo comparison
        **Your action: select T4 GPU, then run all cells from top to bottom.**
        Mount the same Google Drive when prompted. No new upload or labeling needed.
        Existing Notebook 03/03B outputs remain intact. This verifies/reuses the eight
        completed model-photo images and generates only the missing twelve.
        Allow roughly 1.5–2 hours generation plus setup; actual time varies.
        No training or LoRA runs here. New GPU execution has not been tested locally.
        The metadata/reuse/review code was CPU-tested with disposable test fixtures.
        '''),code(boot),code(gpu),
        md('## Install the isolated follow-up scripts'),code(sources),
        md('''
        ## Verify all original pairs and source pixels before inference
        Uses the same frozen C001–C020 cases, FASHN model/weights, seed 42,
        30 steps, guidance 1.5, original donor photograph and `model` photo type.
        This is an exploratory extension after inspecting earlier outputs, not
        a fresh confirmatory test. Keep T4 and the original hardware protocol.
        '''),
        code("checked([PY, '-u', CODE/'run_full_reference.py', '--root', ROOT, '--dry-run'], '03C_full20_plan.log')"),
        md('''
        ## Generate twelve missing cases and reuse eight verified successes
        New folder: `10_RUNS/reference_strategy_fashn_modelphoto_full20_v1/`.
        Reused outputs retain their diagnostic provenance and original timings.
        If Colab disconnects, reconnect to T4 and rerun from the top; verified saved
        outputs resume. Integrity mismatches stop rather than silently replacing images.
        '''),
        code("checked([PY, '-u', CODE/'run_full_reference.py', '--root', ROOT], '03C_full20_generation.log')"),
        code(SHOW+'''
        folder=ROOT/'10_RUNS/reference_strategy_fashn_modelphoto_full20_v1'
        status=json.loads((folder/'STATUS.json').read_text())
        print(json.dumps(status,indent=2))
        display(pd.read_csv(folder/'outputs.csv'))
        assert status['complete'], 'Not all twenty succeeded. Inspect the log before reviewing.'
        for path in sorted((folder/'galleries').glob('*.jpg')):
            with Image.open(path) as image: display(image.copy())
        '''),
        md('''
        ## Prepare independent review packets — no scores are filled by AI
        Exactly 80 outputs: 20 CatVTON baseline masks, 20 CatVTON adapted masks,
        20 FASHN cutouts, 20 FASHN original photos. Diagnostic eight are not double counted.
        Every panel uses the same original donor photo for a given case.
        This new `blind_full20_v2` packet preserves any old `blind_v1` review.
        '''),
        code("checked([PY, '-u', CODE/'review_full_comparison.py', 'prepare', '--root', ROOT], '03C_review_prepare.log')\nREVIEW = ROOT/'11_REPORTS/blind_full20_v2'\nprint('YOU download:', REVIEW/'REVIEW_mutee.zip')\nprint('ABDULLAH downloads:', REVIEW/'REVIEW_abdullah.zip')\nprint('Do not open or share the private key until both reviewers finish.')"),
        md('''
        ## Stop here for independent human scoring
        Each ZIP contains 80 numbered comparison images, your CSV and instructions.
        You and Abdullah each inspect all 80 images independently and score five
        criteria 1–5: design, silhouette, identity, artifact cleanliness and edit scope.
        Fill `major_artifact` and `scope_violation` as true/false, and actual review date.
        For a top-only request, copying donor skirt/trousers/dupatta is a scope failure.
        Keep blind IDs unchanged. Do not discuss scores before both finish.

        Upload only the two completed CSVs to:
        `11_REPORTS/blind_full20_v2/reviews_mutee.csv`
        and `11_REPORTS/blind_full20_v2/reviews_abdullah.csv`.
        Replace these blank templates; do not create differently named duplicate CSVs.
        Then open **05B_Independent_Review_and_Report_2026-11-28.ipynb** on CPU.
        Share the completed 03C status/galleries for inspection before scoring if desired.

        Missing adult full-lehenga data remains separate work; no labels or cases are
        fabricated to complete that scope. Current outputs assess top transfer.
        Official source example: https://github.com/fashn-AI/fashn-vton-1.5/blob/7c0f10af3f91ad4048fe9729c470a13ef905d25a/examples/basic_inference.py
        ''')],True)
    save('05B_Independent_Review_and_Report_2026-11-28.ipynb',[
        md('''
        # 05B — Independent review results and report
        **Run this after both reviewers finish and upload their CSVs. CPU runtime is enough.**
        No inference or training runs here. Do not use the older Notebook 05 for this
        new four-condition review. Completed old ratings remain separate.
        Blank/partial ratings remain pending; the notebook never fabricates scores.
        '''),code(boot),
        code(payload(['review_full_comparison.py'])),
        md('''
        ## Check the review files
        If either file is absent, run the final packet-preparation cell in 03C first.
        Finish all 80 rows per reviewer, preserving IDs, then replace these templates.
        Major-artifact and scope-violation fields must be true/false, not yes/no.
        '''),code('''
        REVIEW=ROOT/'11_REPORTS/blind_full20_v2'
        for who in ['mutee','abdullah']:
            path=REVIEW/f'reviews_{who}.csv'
            assert path.is_file(), f'Missing review file: {path}'
            print(who, path)
        '''),
        md('## Validate and calculate descriptive results'),
        code("checked([PY, '-u', CODE/'review_full_comparison.py', 'evaluate', '--root', ROOT], '05B_review_results.log')"),
        code(SHOW+'''
        RESULTS=REVIEW/'results'
        print((RESULTS/'REPORT.txt').read_text())
        display(pd.read_csv(RESULTS/'per_condition_and_scenario.csv'))
        display(pd.read_csv(RESULTS/'paired_case_deltas.csv'))
        print('Export:',REVIEW/'RESULTS_EXPORT.zip')
        '''),
        md('''
        ## How to interpret
        Acceptance requires both reviewers to give every criterion >=4 and mark
        both major_artifact and scope_violation false. Missing reviews are pending.
        Compare CatVTON baseline vs adapted masks separately from FASHN cutout vs
        original-photo strategy. Neither is evidence that VTON LoRA improved results.
        Repeated recipients and prior case exposure limit generalization.
        Physical fit, perfect embroidery and full adult bridal capability are unproven.
        Show failures as well as selected successes in the committee demonstration.
        ''' )])

if __name__=='__main__':build()

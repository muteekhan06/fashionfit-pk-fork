"""Export actual status and artifacts without repackaging weights or source data."""
import json
import math
import zipfile
from collections import Counter
from .data import read_csv,write_csv,write_json,sha

def wilson(k,n):
    if not n: return None,None
    z=1.96; p=k/n; d=1+z*z/n
    mid=(p+z*z/(2*n))/d
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return max(0,mid-half),min(1,mid+half)

def export(root):
    folder=root/'11_REPORTS'; folder.mkdir(parents=True,exist_ok=True)
    segmentation=[]; runs=[]
    for f in sorted((root/'10_RUNS').glob('*/metrics.json')):
        for domain,m in json.loads(f.read_text()).items():
            segmentation.append(dict(study=f.parent.name,domain=domain,N=m['N'],foreground_miou=m['supported_foreground_miou'],pixel_accuracy=m['pixel_accuracy']))
    for p in sorted((root/'10_RUNS').glob('*/protocol.json')):
        config=json.loads(p.read_text())
        if 'cases' not in config: continue
        planned=len(config['cases'])*len(config['parser_kinds'])
        records=read_csv(p.parent/'outputs.csv') if (p.parent/'outputs.csv').exists() else []
        counts=Counter(r['status'] for r in records)
        runs.append(dict(study=p.parent.name,planned=planned,succeeded=counts['succeeded'],failed=counts['failed'],filtered=counts['filtered'],not_run=max(0,planned-len(records))))
    write_csv(folder/'segmentation_summary.csv',segmentation,['study','domain','N','foreground_miou','pixel_accuracy'])
    write_csv(folder/'generation_completeness.csv',runs,['study','planned','succeeded','failed','filtered','not_run'])
    human=folder/'blind_v1/per_scenario_results.csv'
    reviews=read_csv(human) if human.exists() else []
    for r in reviews:
        lo,hi=wilson(int(r['accepted']),int(r['complete_two_reviewer_outputs']))
        r['wilson95_low']=lo; r['wilson95_high']=hi
    if reviews: write_csv(folder/'human_acceptance_with_uncertainty.csv',reviews)
    conclusion=('FASHIONFIT-PK — V4 EVIDENCE EXPORT\n\n'
        'Read segmentation_summary.csv and generation_completeness.csv. Each row reports actual executed evidence. '
        'Failures, filtered and not-run cases remain in the generation denominator. '
        'Human acceptance is conditional on completed independent reviewer pairs, with its N explicitly shown; '
        'it is not percentage try-on accuracy. Wilson intervals describe the small reviewed sample only; '
        'repeated recipients/designs reduce independence. No claim of universal perfection or physical fit.\n\n'
        'Catalog identity overlap, visible-fabric pseudo references, no paired target ground truth, '
        'small samples and geometry differences remain limitations. See the supplied architecture document.\n')
    (folder/'FINAL_STATUS.txt').write_text(conclusion,encoding='utf-8')
    destination=root/'13_EXPORTS/FashionFit_Advisor_V4_Results.zip'; destination.parent.mkdir(parents=True,exist_ok=True)
    include=[]
    for p in sorted((root/'10_RUNS').rglob('*')):
        if p.is_file() and (p.suffix in {'.csv','.json'} or p.parent.name in {'overlays','outputs'} and p.suffix in {'.jpg','.png'}): include.append(p)
    include.extend(p for p in sorted(folder.glob('*')) if p.is_file() and p.suffix in {'.txt','.csv','.json'})
    # Private blind mappings, source catalogs, model weights, environment tokens and execution logs are excluded.
    if human.exists(): include.append(human)
    receipt={str(p.relative_to(root)):sha(p) for p in include}
    write_json(root/'13_EXPORTS/RESULTS_RECEIPT.json',receipt)
    with zipfile.ZipFile(destination,'w',zipfile.ZIP_DEFLATED) as z:
        for p in include: z.write(p,p.relative_to(root).as_posix())
        z.write(root/'13_EXPORTS/RESULTS_RECEIPT.json','RESULTS_RECEIPT.json')
    print('Results export:',destination)
    print('Private committee-use export; catalog-derived image rights remain source-specific. Do not publish by default.')

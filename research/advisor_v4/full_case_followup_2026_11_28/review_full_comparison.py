"""Versioned 80-output review: original donor photo in every panel, no duplicate 03B rows."""
import argparse
import csv
import json
import random
import statistics
import zipfile
from collections import defaultdict
from datetime import date
from pathlib import Path
from PIL import Image,ImageDraw,ImageOps
from fashionfit_v4.data import read_csv,write_csv,write_json,sha,freeze

RUNS=('benchmark_baseline_catvton','benchmark_universal_catvton','benchmark_baseline_fashn_vton_1_5','reference_strategy_fashn_modelphoto_full20_v1')
CASES=tuple(f'C{i:03}' for i in range(1,21))
FOLDER='blind_full20_v2'
SCORES=('design_score','silhouette_score','identity_score','artifact_score','scope_score')
FIELDS=('output_id','reviewer_id',*SCORES,'major_artifact','scope_violation','notes','reviewed_at')
INSTRUCTIONS='''INDEPENDENT REVIEW - ALL 80 OUTPUTS
Each image shows: original donor, recipient before try-on, generated result.
Every request is TOP ONLY. Donor trousers/skirts/dupatta should not be imported;
recipient lower clothing and unrelated clothing should remain where possible.
Evaluate the visible kurta/choli, not hidden fabric behind hair/hands/dupatta.
Do not penalize absence of donor trousers/dupatta: they are outside this request.

Fill only your own reviews CSV. Do not discuss scores until both finish.
output_id and reviewer_id are already filled; do not change IDs or row count.
Scores must be integers 1..5: 1 poor, 2 weak, 3 mixed, 4 good, 5 very good.
design_score: donor color, print/embroidery, neckline and border fidelity.
silhouette_score: top construction, length, sleeves and natural drape.
identity_score: recipient face, apparent age, body and pose preservation.
artifact_score: 5 clean, 1 severe distortions, gaps, extra parts or fabric bleeding.
scope_score: 5 edits confined to intended top; 1 major unrelated outfit changes.
major_artifact: true/false for a major visible failure, wrong garment/identity,
missing fabric or severe distortion. Minor print differences can reduce design
score without automatically making major_artifact=true.
scope_violation: true/false if unrelated skirt/trousers/dupatta is clearly changed
or imported, beyond small unavoidable boundary differences.
notes: explain important failures, e.g. donor skirt copied, altered embroidery.
reviewed_at: actual date YYYY-MM-DD. Never fill a date for an unreviewed output.
If an image is ambiguous, record uncertainty in notes. Never invent a score.

These are visual appearance ratings, not physical sizing/fit measurements.
Prespecified strict acceptance: all five scores >=4, both booleans false,
and both reviewers independently satisfy those conditions. This rule is not
chosen after seeing human scores. No AI-generated human ratings are provided.
'''

def collect(root):
    frozen={r['image_id']:r for r in read_csv(root/'05_SPLITS/frozen.csv')}
    original=json.loads((root/'10_RUNS/benchmark_baseline_fashn_vton_1_5/protocol.json').read_text())
    cases={r['case_id']:r for r in original['cases']}
    if set(cases)!=set(CASES):raise ValueError('Expected original 20-case plan')
    records=[];hashes={}
    def digest(path):
        path=str(path)
        if path not in hashes:hashes[path]=sha(path)
        return hashes[path]
    for run in RUNS:
        print('[review audit] Checking 20 outputs and inputs:',run,flush=True)
        path=root/'10_RUNS'/run/'outputs.csv'
        rows=read_csv(path)
        if len(rows)!=20 or {r['case_id'] for r in rows}!=set(CASES):raise ValueError('Need all 20 unique outputs before freezing review: '+run)
        for r in sorted(rows,key=lambda x:x['case_id']):
            c=cases[r['case_id']]
            if any(r[k]!=c[k] for k in ['source_image_id','target_image_id','scenario']):raise ValueError('Pairing mismatch: '+run)
            if r['status']!='succeeded' or digest(r['output_path'])!=r['output_sha256']:raise ValueError('Missing/changed output: '+r['output_id'])
            for k in ['source_image_id','target_image_id']:
                iid=c[k]
                if frozen[iid]['split']!='test' or digest(frozen[iid]['image_path'])!=original['inputs'][iid]['image']:raise ValueError('Changed input or non-test image')
            records.append(dict(r,study=run,review_reference_path=frozen[c['source_image_id']]['image_path'],review_person_path=frozen[c['target_image_id']]['image_path']))
    if len({r['output_id'] for r in records})!=80:raise ValueError('Duplicate output identities')
    return records

def prepare(root):
    records=collect(root);folder=root/'11_REPORTS'/FOLDER
    freeze(folder/'private/packet_lock.json',dict(records=records,criteria=INSTRUCTIONS))
    random.Random(20261128).shuffle(records)
    key=[dict(blind_id=f'BLIND_{i:03}',**r) for i,r in enumerate(records,1)]
    write_csv(folder/'private/KEY.csv',key)
    images=folder/'images';images.mkdir(parents=True,exist_ok=True)
    for n,r in enumerate(key,1):
        pane=Image.new('RGB',(1200,660),'white');draw=ImageDraw.Draw(pane)
        for j,(field,label) in enumerate([('review_reference_path','Original donor'),('review_person_path','Recipient before'),('output_path',r['blind_id']+' result')]):
            with Image.open(r[field]) as im:im=ImageOps.contain(im.convert('RGB'),(395,620))
            pane.paste(im,(400*j+(400-im.width)//2,35));draw.text((400*j+8,8),label,fill='black')
        pane.save(images/(r['blind_id']+'.jpg'),quality=95)
        if n%10==0:print(f'[review panels] {n}/80',flush=True)
    (folder/'INSTRUCTIONS.txt').write_text(INSTRUCTIONS,encoding='utf-8')
    for who,seed in [('mutee',191),('abdullah',577)]:
        path=folder/f'reviews_{who}.csv'
        if not path.exists():
            rows=[dict(output_id=r['blind_id'],reviewer_id=who) for r in key];random.Random(seed).shuffle(rows);write_csv(path,rows,FIELDS)
        with zipfile.ZipFile(folder/f'REVIEW_{who}.zip','w',zipfile.ZIP_DEFLATED) as z:
            z.write(path,path.name);z.write(folder/'INSTRUCTIONS.txt','INSTRUCTIONS.txt')
            for p in sorted(images.glob('BLIND_*.jpg')):z.write(p,'images/'+p.name)
    write_json(folder/'PREPARATION_STATUS.json',dict(outputs=80,raters=2,total_expected_ratings=160,gpu_required=False,ratings_filled_by_ai=False,
        full_bridal_pending=True,interpretation='four conditions on same 20 existing cases, exploratory; 03B diagnostic outputs not double counted'))
    print('Review packets ready:',folder,flush=True)
    return folder

def load_reviews(folder,key):
    known={r['blind_id'] for r in key};ratings=defaultdict(dict);pending=0
    for who in ['mutee','abdullah']:
        rows=read_csv(folder/f'reviews_{who}.csv')
        if len(rows)!=80 or {r['output_id'] for r in rows}!=known:raise ValueError('Review CSV has missing/duplicate/unknown rows: '+who)
        for r in rows:
            if r['reviewer_id']!=who:raise ValueError('Wrong reviewer identity')
            if all(not r.get(k,'').strip() for k in (*SCORES,'major_artifact','scope_violation','reviewed_at')):pending+=1;continue
            if any(r.get(k) not in {'1','2','3','4','5'} for k in SCORES):raise ValueError('Complete all five integer scores for '+r['output_id'])
            if any(r.get(k,'').lower() not in {'true','false'} for k in ['major_artifact','scope_violation']):raise ValueError('Booleans must be true/false')
            date.fromisoformat(r['reviewed_at'])
            ratings[r['output_id']][who]=r
    return ratings,pending

def evaluate(root):
    folder=root/'11_REPORTS'/FOLDER
    key=read_csv(folder/'private/KEY.csv')
    # Check raw evidence and frozen review membership without regenerating packets.
    current=collect(root)
    lock=json.loads((folder/'private/packet_lock.json').read_text())
    if lock!=json.loads(json.dumps(dict(records=current,criteria=INSTRUCTIONS))):raise ValueError('Review membership/criteria changed; create a new version')
    expected=list(current);random.Random(20261128).shuffle(expected)
    if len(key)!=80:raise ValueError('Blind key length differs')
    for i,(actual,want) in enumerate(zip(key,expected),1):
        if actual['blind_id']!=f'BLIND_{i:03}' or any(actual.get(k,'')!=str(v) for k,v in want.items()):
            raise ValueError('Blind key changed; preserve the original mapping')
    ratings,pending=load_reviews(folder,key)
    groups=defaultdict(list)
    for r in key:groups[(r['study'],r['scenario'])].append(r);groups[(r['study'],'ALL')].append(r)
    def accepted(r):return all(int(r[k])>=4 for k in SCORES) and all(r[k].lower()=='false' for k in ['major_artifact','scope_violation'])
    summary=[]
    for (study,scenario),rs in sorted(groups.items()):
        done=[r for r in rs if len(ratings[r['blind_id']])==2]
        vals=[v for r in done for v in ratings[r['blind_id']].values()]
        n=sum(all(accepted(v) for v in ratings[r['blind_id']].values()) for r in done)
        row=dict(study=study,scenario=scenario,outputs=len(rs),complete_two_reviewer_outputs=len(done),accepted_by_both=n,acceptance_rate=n/len(done) if done else None,
            mean_inference_seconds=statistics.mean(float(r['seconds']) for r in rs))
        for s in SCORES:row['mean_'+s]=statistics.mean(int(v[s]) for v in vals) if vals else None
        summary.append(row)
    write_csv(folder/'results/per_condition_and_scenario.csv',summary)
    by_case={(r['case_id'],r['study']):r for r in key};pairs=[]
    comparisons=[('target_mask',RUNS[0],RUNS[1]),('reference_workflow',RUNS[2],RUNS[3])]
    for name,a,b in comparisons:
        for cid in CASES:
            ra,rb=by_case[(cid,a)],by_case[(cid,b)]
            if len(ratings[ra['blind_id']])!=2 or len(ratings[rb['blind_id']])!=2:continue
            row=dict(comparison=name,case_id=cid,scenario=ra['scenario'],recipient_image_id=ra['target_image_id'])
            for score in SCORES:
                row['delta_'+score]=statistics.mean(int(v[score]) for v in ratings[rb['blind_id']].values())-statistics.mean(int(v[score]) for v in ratings[ra['blind_id']].values())
            pairs.append(row)
    write_csv(folder/'results/paired_case_deltas.csv',pairs,('comparison','case_id','scenario','recipient_image_id',*('delta_'+s for s in SCORES)))
    complete=sum(len(ratings[r['blind_id']])==2 for r in key)
    status=dict(outputs=80,complete_two_reviewer_outputs=complete,pending_ratings=pending,all_human_reviews_complete=complete==80,
        unique_recipients=len({r['target_image_id'] for r in key}),full_bridal_pending=True,
        conclusion='Await independent ratings before judging acceptance.' if complete<80 else 'Read paired descriptive results. No fit/100% accuracy or independent-person significance claim.')
    write_json(folder/'results/STATUS.json',status)
    text='FASHIONFIT FULL-CASE COMPARISON\n\n'+json.dumps(status,indent=2)+'\n\n'
    text+='Four conditions x 20 existing cases. Diagnostic eight are reused with recorded provenance, not counted twice. Model-photo strategy changes reference input plus intended processing. CatVTON comparison changes target parsing masks. No VTON LoRA was used.\n'
    text+='Known qualitative failures include embroidered-detail changes and unintended donor skirt/dupatta transfer. Show failures alongside selected demo successes. Adult full-lehenga evaluation remains missing; formal tops do not establish full bridal capability.\n'
    text+='Ratings are ordinal descriptive measurements. Repeated recipients and exposed cases are not a new independent benchmark. Segmentation performance does not establish downstream VTON gain.\n'
    (folder/'results/REPORT.txt').write_text(text,encoding='utf-8')
    with zipfile.ZipFile(folder/'RESULTS_EXPORT.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted((folder/'results').glob('*')):z.write(p,'results/'+p.name)
        z.write(folder/'INSTRUCTIONS.txt','INSTRUCTIONS.txt')
        for who in ['mutee','abdullah']:z.write(folder/f'reviews_{who}.csv',f'reviews_{who}.csv')
    print(text,flush=True);return status

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','evaluate']);p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    (prepare if a.action=='prepare' else evaluate)(a.root)

if __name__=='__main__':main()

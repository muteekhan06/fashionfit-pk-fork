"""Neutral review exports with honest domain/scenario completion reporting."""
import hashlib
import json
import random
import zipfile
from collections import defaultdict,Counter
from datetime import date
from PIL import Image,ImageOps,ImageDraw
from .data import read_csv,write_csv,write_json,freeze,sha

FIELDS=['output_id','reviewer_id','design_score','silhouette_score','identity_score','artifact_score','major_artifact','notes','reviewed_at']
SCORES=FIELDS[2:6]

def make_packet(root):
    records=[]
    for p in sorted((root/'10_RUNS').glob('*/outputs.csv')):
        for r in read_csv(p):
            if r['status']=='succeeded':
                if sha(r['output_path'])!=r['output_sha256']: raise ValueError('Changed output file: '+r['output_id'])
                records.append(dict(r,study=p.parent.name))
    if not records: raise ValueError('No successful neural outputs to review')
    folder=root/'11_REPORTS/blind_v1'; folder.mkdir(parents=True,exist_ok=True)
    freeze(folder/'packet_lock.json',records)
    random.Random(20261126).shuffle(records)
    key=[]
    for i,r in enumerate(records,1):
        bid=f'BLIND_{i:03}'; key.append(dict(blind_id=bid,**r))
        p=folder/'images'/(bid+'.jpg'); p.parent.mkdir(parents=True,exist_ok=True)
        if p.exists(): continue
        panel=Image.new('RGB',(900,450),'white'); draw=ImageDraw.Draw(panel)
        for j,field in enumerate(['reference_path','person_path','output_path']):
            im=ImageOps.contain(Image.open(r[field]).convert('RGB'),(300,410)); panel.paste(im,(300*j,30))
        for j,label in enumerate(['Reference (visible fabric)','Recipient',bid+' generated result']): draw.text((300*j+3,5),label,fill='black')
        panel.save(p)
    write_csv(folder/'PRIVATE_KEY.csv',key)
    instructions=('Inspect source, recipient and output. Verify recipient age group and identity are preserved. '
        'Score design, silhouette, identity and artifact cleanliness 1(worst)..5(best). '
        'major_artifact=true for major distortion, incorrect age/identity or missing/wrong garment. '
        'For cross-age, assess visual pattern transfer, not physical fit. Put age/recipient or garment-type errors in notes. '
        'Do not share ratings until both reviewers finish. Use actual review date YYYY-MM-DD.\n')
    (folder/'INSTRUCTIONS.txt').write_text(instructions,encoding='utf-8')
    for who in ['mutee','abdullah']:
        csvpath=folder/f'reviews_{who}.csv'
        if not csvpath.exists(): write_csv(csvpath,[dict(output_id=r['blind_id'],reviewer_id=who) for r in key],FIELDS)
        archive=folder/f'REVIEW_{who}.zip'
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            z.write(csvpath,csvpath.name); z.write(folder/'INSTRUCTIONS.txt','INSTRUCTIONS.txt')
            for p in sorted((folder/'images').glob('*.jpg')): z.write(p,'images/'+p.name)
    print('Review packets:',folder); return key

def evaluate(root):
    key=make_packet(root); folder=root/'11_REPORTS/blind_v1'; known={k['blind_id']:k for k in key}; reviews=defaultdict(dict); pending=0
    for who in ['mutee','abdullah']:
        for r in read_csv(folder/f'reviews_{who}.csv'):
            if all(not r.get(k,'').strip() for k in SCORES+['major_artifact','reviewed_at']): pending+=1; continue
            if r['output_id'] not in known or r['reviewer_id']!=who: raise ValueError('Unknown reviewer or blind output')
            if any(r.get(k) not in {'1','2','3','4','5'} for k in SCORES): raise ValueError('Every score must be an integer 1..5')
            if r.get('major_artifact','').lower() not in {'true','false'}: raise ValueError('major_artifact must be true/false')
            date.fromisoformat(r['reviewed_at'])
            if who in reviews[r['output_id']]: raise ValueError('Duplicate reviewer/output')
            reviews[r['output_id']][who]=r
    groups=defaultdict(list)
    def accepted(r): return all(int(r[k])>=4 for k in SCORES) and r['major_artifact'].lower()=='false'
    for r in key: groups[(r['study'],r['scenario'],r['model_id'],r['condition'])].append(r)
    table=[]
    for (study,scenario,model,condition),rows in sorted(groups.items()):
        done=[r for r in rows if set(reviews[r['blind_id']])=={'mutee','abdullah'}]
        n=sum(all(accepted(v) for v in reviews[r['blind_id']].values()) for r in done)
        table.append(dict(study=study,scenario=scenario,model=model,condition=condition,outputs=len(rows),complete_two_reviewer_outputs=len(done),
            accepted=n,acceptance_rate=n/len(done) if done else None,mean_seconds=sum(float(r['seconds']) for r in rows)/len(rows)))
    write_csv(folder/'per_scenario_results.csv',table)
    required={'adult_to_adult','child_to_child','adult_to_child','child_to_adult','bridal_upper','bridal_full'}
    coverage=required-{r['scenario'] for r in key}
    status=dict(successful_outputs=len(key),pending_review_rows=pending,missing_scenarios=sorted(coverage),
        all_required_scenarios_generated=not coverage,interpretation='small catalog-derived appearance-transfer study; no fit or 100% accuracy claim')
    write_json(folder/'status.json',status)
    text='ADVISOR-REQUIRED SCOPE: RESULTS STATUS\n\n'+json.dumps(status,indent=2)+'\n\n'
    text+='Read per_scenario_results.csv. Incomplete reviewer pairs are pending. Missing domains/scenarios remain pending, never passed. Source references are visible-fabric pseudo cutouts, not independent product photographs.\n'
    (folder/'CONCLUSION.txt').write_text(text,encoding='utf-8'); print(text)
    return table

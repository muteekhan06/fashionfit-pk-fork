import argparse
from pathlib import Path
from .data import read_csv,write_csv,write_json,freeze,build_inventory,import_coco,require_domains,grouped_splits

def main():
    p=argparse.ArgumentParser(description='Advisor-required adult/kids/bridal/cross-age research')
    p.add_argument('action',choices=['audit','import','cases','train','evaluate','vton','ablation','review','serve','lora'])
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--drive',type=Path,default=Path('/content/drive/MyDrive'))
    p.add_argument('--model',choices=['catvton','fashn_vton_1_5'],default='catvton')
    p.add_argument('--parser',choices=['baseline','gold','universal'],default='baseline')
    p.add_argument('--epochs',type=int,default=25)
    p.add_argument('--split',choices=['val','test'],default='test')
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--updates',type=int,default=300)
    args=p.parse_args(); root=args.root
    if args.action=='audit': build_inventory(root,args.drive)
    elif args.action=='import':
        inventory=read_csv(root/'03_METADATA/inventory.csv')
        adult=args.drive/'FashionFit_PK_FYP2_Research/01_PK_VTON_DATASET/gold_4class_masks/FashionFit-PK-4Class.coco-segmentation.zip'
        new=root/'04_ANNOTATION/incoming/V3_REVIEWED.coco.zip'
        reviews=root/'04_ANNOTATION/reviewed_images.csv'
        if not new.is_file() or not reviews.is_file(): raise FileNotFoundError('Need V3_REVIEWED.coco.zip and actual reviewed_images.csv; see the annotation guide.')
        rows=import_coco(root,adult,inventory,[],historical=True)+import_coco(root,new,inventory,read_csv(reviews))
        if len({r['image_id'] for r in rows})!=len(rows): raise ValueError('Duplicate imported images')
        rows=grouped_splits(rows); require_domains(rows)
        freeze(root/'05_SPLITS/frozen_lock.json',rows); write_csv(root/'05_SPLITS/frozen.csv',rows)
        write_json(root/'03_METADATA/reviewed_counts.json',{d:sum(r['domain']==d for r in rows) for d in ['adult_pret','kids_ethnic','wedding_formals']})
        print('Frozen reviewed images:',len(rows))
    elif args.action=='cases':
        from .vton import case_gallery
        case_gallery(root)
    elif args.action=='train':
        from .segmentation import train
        train(root,epochs=args.epochs)
    elif args.action=='evaluate':
        from .segmentation import evaluate,BASE
        ckpt=BASE if args.parser=='baseline' else (args.drive/'FashionFit_PK_FYP2_Research/02_SEGFORMER_4CLASS_RUNS/segformer_b2_4class_gold_v1/best_checkpoint' if args.parser=='gold' else root/'09_MODELS/universal_b2/best_checkpoint')
        evaluate(root,ckpt,args.parser,split=args.split)
    elif args.action in {'vton','ablation'}:
        from .vton import run
        run(root,args.model,args.parser,ablation=args.action=='ablation',lora=args.checkpoint)
    elif args.action=='review':
        from .review import evaluate
        evaluate(root)
    elif args.action=='serve':
        from .server import serve
        serve(root,args.parser)
    else:
        from .lora import train
        train(root,updates=args.updates)

if __name__=='__main__': main()

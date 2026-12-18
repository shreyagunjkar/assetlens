"""Aggregate measurements, paired cluster intervals, charts and visual error evidence."""
import json,shutil
from pathlib import Path
import numpy as np,pandas as pd
from PIL import Image,ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import read
root=Path('results'); assets=read('data/assets.jsonl'); queries=read('data/queries.jsonl'); byid={r['asset_id']:r for r in assets}; qid={q['query_id']:q for q in queries}
selection=json.loads(Path('artifacts/selection.json').read_text()); winner=selection['winner']
records=[]
for name in ['tfidf','clip','rank64','rank16','temp002','seed43','seed44']:
    summary=pd.read_csv(root/f'{name}-test/summary.csv')
    for _,r in summary.iterrows(): records.append(dict(model=name,**r.to_dict()))
frame=pd.DataFrame(records); frame.to_csv(root/'comparison.csv',index=False)
fig,axes=plt.subplots(1,2,figsize=(11,4))
for ax,mode in zip(axes,['text','image']):
    subset=frame[(frame.modality==mode)&frame.model.isin(['tfidf','clip','rank64','rank16','temp002'])]
    ax.bar(subset.model,subset['recall@10']); ax.set_title(mode+' · Recall@10'); ax.set_ylim(0,1); ax.tick_params(axis='x',rotation=30)
fig.tight_layout(); fig.savefig(root/'comparison.png',dpi=160); plt.close(fig)
paired={}
base=pd.read_csv(root/'clip-test/per_query.csv'); rng=np.random.default_rng(42)
for name in ['rank64','rank16','temp002']:
    other=pd.read_csv(root/f'{name}-test/per_query.csv')
    joined=base.merge(other,on=['query_id','group_id','modality'],suffixes=('_base','_new'))
    for mode,part in joined.groupby('modality'):
        for metric in ['recall@10','mrr']:
            tmp=part[['group_id']].copy(); tmp['delta']=part[metric+'_new']-part[metric+'_base']
            sums=tmp.groupby('group_id').delta.sum().to_numpy(); counts=tmp.groupby('group_id').size().to_numpy()
            indices=rng.integers(len(sums),size=(1000,len(sums)))
            draws=sums[indices].sum(1)/counts[indices].sum(1)
            paired[f'{name}_{mode}_{metric}']=dict(delta=float(tmp.delta.mean()),ci95=np.percentile(draws,[2.5,97.5]).tolist())
(root/'paired_intervals.json').write_text(json.dumps(paired,indent=2))
# Three seeds use identical rank64/temp0.07 configuration, not the selected rank16 head.
seeds=frame[frame.model.isin(['rank64','seed43','seed44'])]
seeds.groupby('modality')[['recall@10','mrr']].agg(['mean','std']).to_csv(root/'seed_stability.csv')
cat=pd.read_csv(root/f'{winner}-test/categories.csv'); cat.groupby('modality')[['recall@10','mrr']].mean().to_csv(root/'category_macro.csv')
textcat=cat[cat.modality=='text'].sort_values('recall@10'); shown=pd.concat([textcat.head(10),textcat.tail(10)])
fig,ax=plt.subplots(figsize=(9,7)); ax.barh(shown.category,shown['recall@10']); ax.set_xlabel('Recall@10'); fig.tight_layout(); fig.savefig(root/'categories.png',dpi=150);plt.close(fig)
errors=read(root/f'{winner}-test/error_review.jsonl'); scores=pd.read_csv(root/f'{winner}-test/per_query.csv').set_index('query_id')
selected=sorted(errors,key=lambda e:scores.loc[e['query_id'],'mrr'])[:12]
# Eight rows per page, each query plus top five results. Individual source attribution remains in manifest.
for page in range(2):
    examples=selected[page*6:(page+1)*6]; canvas=Image.new('RGB',(1200,len(examples)*205),'white'); draw=ImageDraw.Draw(canvas)
    for row,e in enumerate(examples):
        q=qid[e['query_id']]; y=row*205
        label=q.get('text',q['query_id'])[:55]; draw.text((5,y+5),label,fill='black')
        cells=([q['image']] if q['modality']=='image' else [byid[q['positives'][0]]['image']])+[byid[u]['image'] for u in e['top10'][:5]]
        for col,path in enumerate(cells):
            im=Image.open(path).convert('RGB'); im.thumbnail((185,145)); canvas.paste(im,(col*200,y+28))
            title=('query' if q['modality']=='image' else 'relevant example') if col==0 else byid[e['top10'][col-1]]['categories'][0]
            draw.text((col*200,y+177),title[:25],fill='black')
    canvas.save(root/f'failures-{page+1}.jpg')
# Diagnose observable failure slices without pretending automated flags are causal human judgments.
merged=pd.read_csv(root/f'{winner}-test/per_query.csv')
analysis=[]
for mode,part in merged.groupby('modality'):
    analysis.append(dict(modality=mode,queries=len(part),no_hit_at10=int((part['hit@10']==0).sum()),not_top1=int((part['hit@1']==0).sum()),categories=part.category.nunique()))
(root/'error_counts.json').write_text(json.dumps(analysis,indent=2))
metadata=dict(assets=len(assets),queries=len(queries),modalities=pd.Series([q['modality'] for q in queries]).value_counts().to_dict(),
    query_splits=pd.Series([q['split'] for q in queries]).value_counts().to_dict(),selected=winner)
(root/'run_summary.json').write_text(json.dumps(metadata,indent=2)); print(frame.to_string(index=False)); print(json.dumps(paired,indent=2))

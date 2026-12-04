#!/usr/bin/env python3
"""Per-step STOP scores for the D2 stop_auc-selected checkpoint on the same val set,
plus an offline task73 frame replay. Read-only; no simulator, no threshold change."""
import csv, json, math, sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
ROOT=Path('/root/claude-code-backup-20261028/code/uav_rgb')
D=Path('/root/rivermind-data/uav_rgb')
CKPT=D/'exp-direct-dino-stopselect-v1-20261204-225442/best.pt'
OUT=Path('/root/claude-code-backup-20261028/audit-2026-12-04-alvln/STATISTICS/stop_probe')
OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(ROOT))
from proto import direct_vln as dv
from proto.train_direct_vln import scan_episodes

val=scan_episodes(str(D/'t5-640-batch-20261204-0205/collect_val'),expected_split='val')
model,ckpt=dv.load_policy_from_checkpoint(str(CKPT),device='cuda',map_location='cpu')
model.eval()
rows=[]
with torch.no_grad():
 for ei,ep in enumerate(val):
  imgs=[]; 
  for p in ep.frame_files:
   with Image.open(p) as im: imgs.append(torch.from_numpy(np.array(im.convert('RGB'),dtype=np.uint8,copy=True)).permute(2,0,1))
  tok=torch.tensor(dv.encode_instruction(ep.text,model.vocab,model.config.max_instruction_len),device='cuda').unsqueeze(0)
  for st in range(0,len(ep),16):
   chunk=torch.stack(imgs[st:st+16]).unsqueeze(0).to('cuda')
   out=model(chunk,tok)
   n=min(16,len(ep)-st)
   probs=torch.sigmoid(out['stop_logit'].float())[0,:n].cpu().numpy()
   acts=out['action_logits'].float()[0,:n].argmax(-1).cpu().numpy()
   for j in range(n):
    rows.append({'episode_index':ei,'episode_key':ep.key,'step':st+j,'action_pred':int(acts[j]),
                 'stop_true':int(ep.stops[st+j]),'stop_prob':float(probs[j])})

def auc(y,s):
 y=np.array(y); s=np.array(s); p=s[y==1]; n=s[y==0]
 if not len(p) or not len(n): return None
 order=np.argsort(s,kind='mergesort'); ranks=np.empty(len(s)); i=0
 while i<len(s):
  j=i+1
  while j<len(s) and s[order[j]]==s[order[i]]: j+=1
  ranks[order[i:j]]=(i+j-1)/2+1; i=j
 return float((ranks[y==1].sum()-len(p)*(len(p)+1)/2)/(len(p)*len(n)))
y=[r['stop_true'] for r in rows]; s=[r['stop_prob'] for r in rows]
summary={'checkpoint':str(CKPT),'checkpoint_sha':ckpt.get('meta',{}).get('best_checkpoint',{}),'n_frames':len(rows),
         'positives':int(sum(y)),'auc':auc(y,s),'thresholds':{}}
for th in (0.5,0.4,0.35,0.3,0.2,0.1,0.05):
 pred=[x>=th for x in s]
 tp=sum(1 for a,b in zip(pred,y) if a and b); fp=sum(1 for a,b in zip(pred,y) if a and not b)
 fn=sum(1 for a,b in zip(pred,y) if not a and b); tn=len(y)-tp-fp-fn
 summary['thresholds'][str(th)]={'tp':tp,'fp':fp,'fn':fn,'tn':tn,
  'precision':tp/(tp+fp) if tp+fp else None,'recall':tp/(tp+fn) if tp+fn else None}
with (OUT/'d2_val_per_step.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
# task73 offline replay, same frames as v1 audit
EP=D/'task73-v1-cfsitl-Yqw7XH/episode/sage3d_839992/tr_1_0'
text=json.loads((EP.parent.parent/'episodes.jsonl').read_text().strip().splitlines()[0])['text']
tokens=dv.encode_instruction(text,model.vocab,model.config.max_instruction_len)
frames=[]
for i in range(75):
 with Image.open(EP/f'rgb_{i:05d}.png') as im: frames.append(np.array(im.convert('RGB'),dtype=np.uint8,copy=True))
actions=[]; stops=[]; hidden=None
with torch.no_grad():
 for frame in frames:
  o=model.act(frame,tokens,hidden); hidden=o['hidden']
  actions.append(int(o['action'][0])); stops.append(float(o['stop_prob'][0]))
summary['task73']={'action_counts':{dv.ACTION_NAMES[i]:actions.count(i) for i in range(4)},
 'stop_max':max(stops),'stops':stops,'actions':actions}
(OUT/'d2_probe.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
print(json.dumps(summary,indent=2,ensure_ascii=False))

#!/usr/bin/env python3
import csv, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
ROOT='/root/claude-code-backup-20261028/code/uav_rgb'
DATA='/root/rivermind-data/uav_rgb/t5-640-batch-20261204-0205/collect_val'
CKPT='/root/rivermind-data/uav_rgb/exp-direct-dino-v1-20261204-025625/best.pt'
DINO='/root/rivermind-data/DINOv3_weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth'
OUT=Path(__file__).resolve().parent
sys.path.insert(0, ROOT)
from proto import direct_vln as dv
from proto.train_direct_vln import scan_episodes, sha256_file, binary_auc
from proto.dino_encoder import DinoV3Encoder

def ap_ties(scores, labels):
    scores=np.asarray(scores,dtype=np.float64); labels=np.asarray(labels,dtype=np.int64)
    positives=int(labels.sum())
    if positives==0: return None
    order=np.argsort(-scores,kind='mergesort'); s=scores[order]; y=labels[order]
    tp=0; seen=0; ap=0.0; i=0
    while i<len(s):
        j=i+1
        while j<len(s) and s[j]==s[i]: j+=1
        group_pos=int(y[i:j].sum()); tp+=group_pos; seen+=j-i
        ap += group_pos/positives * (tp/seen)
        i=j
    return float(ap)

def summarize(rows, arm):
    gold=np.array([r['gold_action'] for r in rows]); pred=np.array([r[arm+'_action'] for r in rows])
    gs=np.array([r['gold_stop'] for r in rows]); score=np.array([r[arm+'_stop_score'] for r in rows])
    ps=(score>=0.5).astype(np.int64); n=len(gold)
    cm=np.bincount(gold*4+pred,minlength=16).reshape(4,4); per={}; f=[]
    for i,name in enumerate(dv.ACTION_NAMES):
        tp=int(cm[i,i]); sup=int((gold==i).sum()); pc=int((pred==i).sum())
        prec=tp/pc if pc else None; rec=tp/sup if sup else None
        fi=2*prec*rec/(prec+rec) if prec and rec else (0.0 if sup else None)
        if sup: f.append(fi)
        per[name]={'support':sup,'predicted':pc,'true_positive':tp,'precision':prec,'recall':rec,'f1':fi}
    tp=int(((ps==1)&(gs==1)).sum()); fp=int(((ps==1)&(gs==0)).sum())
    fn=int(((ps==0)&(gs==1)).sum()); tn=int(((ps==0)&(gs==0)).sum())
    return {'frames':n,'action':{'accuracy':float((gold==pred).mean()),'macro_f1':float(np.mean(f)),
      'confusion':cm.tolist(),'per_class':per},'stop':{'threshold':0.5,'positive':int(gs.sum()),
      'negative':int(n-gs.sum()),'true_positive':tp,'false_positive':fp,'false_negative':fn,'true_negative':tn,
      'precision':tp/(tp+fp) if tp+fp else None,'recall':tp/(tp+fn) if tp+fn else None,
      'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,'auc':binary_auc(score,gs),
      'average_precision_grouped_ties':ap_ties(score,gs),'confusion':[[tn,fp],[fn,tp]]}}

def main():
    started=time.time(); episodes=scan_episodes(DATA,'val')
    if len(episodes)!=15 or sum(map(len,episodes))!=1019: raise RuntimeError('expected 15 episodes/1019 frames')
    ckpt_sha=sha256_file(CKPT); dino_sha=sha256_file(DINO)
    if dino_sha!='73cec8be7427c8655ceced13ce62f6e20a1fa90d1b4d4a550df17a1144081a7c': raise RuntimeError('DINO SHA mismatch')
    cuda=torch.cuda.is_available()
    if not cuda: raise RuntimeError('CUDA unavailable; no CPU fallback')
    free,total=torch.cuda.mem_get_info()
    if free < 8*1024**3: raise RuntimeError('GPU free memory below 8 GiB gate')
    device=torch.device('cuda:0')
    enc=DinoV3Encoder(weights_path=DINO,device=device,dtype='bfloat16')
    model,ckpt=dv.load_policy_from_checkpoint(CKPT,device=device,encoder=enc,map_location='cpu')
    if ckpt.get('dino',{}).get('sha256')!=dino_sha: raise RuntimeError('checkpoint DINO provenance mismatch')
    # Cache each ordered frame exactly once; no temporal padding or cross-episode batching.
    features=[]; frame_records=[]
    with torch.no_grad():
      for ep in episodes:
        ep_features=[]
        for start in range(0,len(ep),4):
          paths=ep.frame_files[start:start+4]; imgs=[]
          from PIL import Image
          for p in paths:
            with Image.open(p) as im: imgs.append(torch.from_numpy(np.array(im.convert('RGB'),dtype=np.uint8,copy=True)).permute(2,0,1).contiguous())
          tokens,_=enc.encode(torch.stack(imgs))
          ep_features.extend([t.detach().to('cpu',dtype=torch.bfloat16) for t in tokens])
        features.append(ep_features)
        frame_records.append({'key':ep.key,'length':len(ep),'frames':ep.frame_files,'actions':ep.actions.tolist(),'stops':ep.stops.astype(int).tolist(),'tokens':dv.encode_instruction(ep.text,model.vocab,model.config.max_instruction_len)})
    if sum(map(len,features))!=1019: raise RuntimeError('feature cache frame count mismatch')
    rows=[]
    for mode in ('reset16','carry_episode'):
      for ei,(ep,fr) in enumerate(zip(episodes,frame_records)):
        ft=torch.stack(features[ei]).to(device)
        token=torch.tensor(fr['tokens'],device=device,dtype=torch.long).unsqueeze(0)
        with torch.no_grad(), model._autocast():
          lt,sentence=model.text_encoder(token,token.ne(dv.PAD_ID))
          lang=lt.expand(len(ep),-1,-1); sent=sentence.expand(len(ep),-1)
          vis=ft
          fused=model.fusion(vis,lang,sent).unsqueeze(0).float()
          if mode=='reset16':
            temporal_parts=[]
            for st in range(0,len(ep),16):
              h=model.reset_hidden(1,device)
              out,h=model.temporal(fused[:,st:st+16],h)
              temporal_parts.append(out)
            temporal=torch.cat(temporal_parts,dim=1)
          else:
            temporal,_=model.temporal(fused,model.reset_hidden(1,device))
          temporal=model.head_dropout(temporal)
          al=model.action_head(temporal)[0].float().cpu().numpy()
          sl=model.stop_head(temporal).squeeze(-1)[0].float().sigmoid().cpu().numpy()
        if len(al)!=len(ep): raise RuntimeError('prediction/frame alignment failure')
        for step in range(len(ep)):
          rows.append({'episode_index':ei,'episode_key':ep.key,'step':step,'gold_action':int(ep.actions[step]),
             'gold_stop':int(ep.stops[step]),'gold_stop_source':'actions.jsonl:stop_requested',
             mode+'_action':int(al[step].argmax()),mode+'_stop_score':float(sl[step])})
      # fill records per mode; outer mode creates separate arrays, merge below
    # Recompute generation above needs merging by key/step across arms
    merged={}
    for r in rows:
      key=(r['episode_index'],r['step']); merged.setdefault(key,{k:v for k,v in r.items() if not k.endswith('_action') and not k.endswith('_stop_score')})
      merged[key].update({k:v for k,v in r.items() if k.endswith('_action') or k.endswith('_stop_score')})
    final=sorted(merged.values(),key=lambda x:(x['episode_index'],x['step']))
    if len(final)!=1019: raise RuntimeError(f'expected 1019 unique CSV rows, got {len(final)}')
    cfg={'task':'frozen v1 memory ablation; evaluation only','created_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),
      'source_root':ROOT,'source_git_head':os.popen('git -C '+ROOT+' rev-parse HEAD').read().strip(),
      'source_worktree_dirty':True,'data_root':DATA,'ordered_episodes':[{'key':e.key,'frames':len(e)} for e in episodes],
      'episodes':len(episodes),'frames':1019,'arms':['reset16','carry_episode'],'clip_length':16,
      'vision_feature_cache':'frozen DINO patch tokens computed once/frame in episode order; shared across arms; no padding/future/episode mixing',
      'checkpoint':CKPT,'checkpoint_sha256':ckpt_sha,'vocab_source':'embedded checkpoint vocab; unchanged',
      'dino_weights':DINO,'dino_sha256':dino_sha,'device':torch.cuda.get_device_name(0),
      'stop_gold_source':'actions.jsonl field stop_requested','stop_threshold':0.5,'threshold_fitting':False,
      'no_training':True,'torch':torch.__version__,'cuda':torch.version.cuda,
      'gpu_free_start_mb':round(free/2**20),'gpu_total_mb':round(total/2**20)}
    (OUT/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    fields=['episode_index','episode_key','step','gold_action','gold_stop','gold_stop_source','reset16_action','reset16_stop_score','carry_episode_action','carry_episode_stop_score']
    with (OUT/'per_step.csv').open('w',newline='') as f:
      w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(final)
    metrics={'reset16':summarize(final,'reset16'),'carry_episode':summarize(final,'carry_episode'),
      'ordered_frame_count':len(final),'episode_count':len(episodes),'elapsed_seconds':round(time.time()-started,2),
      'source_gold_stop':'actions.jsonl:stop_requested','reset16_historical_reference':{
       'action_accuracy':0.5338567495346069,'action_macro_f1':0.3697665397591046,
       'stop_confusion_tn_fp_fn_tp':[1004,2,13,0],'stop_auc':0.7230463373604527}}
    (OUT/'results.json').write_text(json.dumps(metrics,indent=2)+'\n')
    print(json.dumps(metrics,indent=2))
if __name__=='__main__': main()

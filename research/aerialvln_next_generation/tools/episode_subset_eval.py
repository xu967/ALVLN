#!/usr/bin/env python3
"""Per-episode accuracy on named subsets of one split."""
from __future__ import annotations
import argparse, collections, json, os, sys
import torch
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import offline_baseline as ob

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--ckpt",required=True); ap.add_argument("--out",required=True)
    ap.add_argument("--split",default="val_seen"); ap.add_argument("--groups",required=True)
    a=ap.parse_args(); torch.set_num_threads(2)
    dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st=torch.load(a.ckpt,map_location="cpu"); cfg=st.get("config",{})
    tt=cfg.get("token_text",False); tm=ob.load_text_map(tt)
    model=ob.TemporalPolicy(d=cfg.get("d",384),layers=cfg.get("layers",4),heads=cfg.get("heads",8),
        aux=False,token_text=tt,max_len=int(st["model"]["pos.weight"].shape[0])).to(dev).eval()
    model.load_state_dict(st["model"])
    groups=json.load(open(a.groups))
    rows=[r for r in ob.load_rows() if r["split"]==a.split]
    ds=ob.SampleSet(rows,tm); acc=collections.defaultdict(list)
    for i in range(len(ds)):
        feats,txt,actions,poses,row,tmask=ds.get(i)
        t=min(len(feats),len(actions))
        img=feats[:t].float().unsqueeze(0).to(dev)
        if tt:
            tx=txt.unsqueeze(0).to(dev); tm2=tmask.unsqueeze(0).to(dev)
            with torch.no_grad(): logits,_=model(img,tx,txt_mask=tm2)
        else:
            tx=txt.unsqueeze(0).to(dev)
            with torch.no_grad(): logits,_=model(img,tx)
        pred=logits[0].argmax(-1).cpu(); ok=(pred==actions[:t]).float().mean().item()
        g=groups.get(row["episode_id"],"other"); acc[g].append(ok)
    out={k:{"episodes":len(v),"mean_step_accuracy":round(sum(v)/len(v),4)} for k,v in acc.items()}
    json.dump({"ckpt":a.ckpt,"split":a.split,"groups":out},open(a.out,"w"),indent=2)
    print(json.dumps(out,indent=2))
if __name__=="__main__": main()

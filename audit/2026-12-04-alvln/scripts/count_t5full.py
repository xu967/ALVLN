import json,os,sys,collections,re
root=sys.argv[1]
CJK=re.compile(r'[一-鿿]')
for split in ("train","val"):
    p=os.path.join(root,split); eps=sorted(os.listdir(p))
    ae=collections.Counter(); ax=collections.Counter(); steps=0; frames_ref=0; frames_exist=0
    rgb_ok=0; coll=0; text_fields=collections.Counter(); stop=0; lens=[]
    for e in eps:
        ap=os.path.join(p,e,"actions.jsonl")
        n=0
        for line in open(ap,encoding='utf-8'):
            r=json.loads(line); n+=1; steps+=1
            ae[r.get("action_expert")]+=1; ax[r.get("action_executed")]+=1
            if r.get("rgb_ok"): rgb_ok+=1
            if r.get("collision"): coll+=1
            if r.get("action_expert")==0 or r.get("action_executed")==0: stop+=1
            f=r.get("frame")
            if f:
                frames_ref+=1
                if os.path.exists(os.path.join(p,e,f)): frames_exist+=1
        lens.append(n)
    print(split,"episodes",len(eps),"steps",steps,"action_expert",dict(sorted(ae.items())),"action_executed",dict(sorted(ax.items())))
    print("  rgb_ok",rgb_ok,"collision",coll,"stop",stop,"frame_refs",frames_ref,"frames_exist",frames_exist,"ep len min/med/max",min(lens),sorted(lens)[len(lens)//2],max(lens))

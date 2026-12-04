import json,os,sys,collections
base=sys.argv[1]
for split in ("collect_train","collect_val","collect_dagger"):
    p=os.path.join(base,split)
    if not os.path.isdir(p): continue
    n=steps=sr=se=0; ae=collections.Counter(); lang=collections.Counter()
    for scene in os.listdir(p):
        sp=os.path.join(p,scene)
        if not os.path.isdir(sp): continue
        for tr in os.listdir(sp):
            tp=os.path.join(sp,tr)
            if not os.path.isdir(tp): continue
            n+=1; ap=os.path.join(tp,"actions.jsonl")
            if os.path.exists(ap):
                for line in open(ap,encoding='utf-8'):
                    r=json.loads(line); steps+=1; ae[r.get("action_expert")]+=1
                    if r.get("stop_requested"): sr+=1
                    if r.get("stop_expert"): se+=1
            mp=os.path.join(tp,"episode_manifest.json")
            if os.path.exists(mp):
                m=json.load(open(mp,encoding='utf-8')); t=m.get("vln",{}).get("text","")
                lang['zh' if any('一'<=c<='鿿' for c in t) else 'en']+=1
    print(split,"eps",n,"steps",steps,"stop_req",sr,"stop_exp",se,"actions",dict(sorted(ae.items())),"lang",dict(lang))

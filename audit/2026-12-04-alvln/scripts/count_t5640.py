import json,os,sys,collections,re
root=sys.argv[1]; CJK=re.compile(r'[一-鿿]')
for split in ("collect_train","collect_val"):
    base=os.path.join(root,split); eps=[]
    for scene in sorted(os.listdir(base)):
        sp=os.path.join(base,scene)
        if not os.path.isdir(sp): continue
        for tr in sorted(os.listdir(sp)):
            tp=os.path.join(sp,tr)
            if os.path.isdir(tp): eps.append(tp)
    ae=collections.Counter(); ax=collections.Counter(); sr=0; se=0; steps=0; png=0; rgbok=0; near=0; depth=0
    types=collections.Counter(); lang=collections.Counter(); lens=[]; bearing=collections.Counter(); budgets=[]
    for e in eps:
        ap=os.path.join(e,"actions.jsonl"); n=0
        for line in open(ap,encoding='utf-8'):
            r=json.loads(line); n+=1; steps+=1
            ae[r.get("action_expert")]+=1; ax[r.get("action_executed")]+=1
            if r.get("stop_requested"): sr+=1
            if r.get("stop_expert"): se+=1
            if r.get("rgb_ok"): rgbok+=1
            if r.get("near_goal"): near+=1
            if r.get("depth_file"): depth+=1
            bearing[r.get("bearing_bin")]+=1
        lens.append(n); png+=sum(1 for f in os.listdir(e) if f.endswith(".png"))
        m=json.load(open(os.path.join(e,"episode_manifest.json"),encoding='utf-8'))
        v=m.get("vln",{}); types[v.get("type")]+=1; budgets.append(v.get("step_budget"))
        t=v.get("text",""); lang["zh" if CJK.search(t) else "en"]+=1
    print(split,"episodes",len(eps),"steps",steps,"png",png,"rgb_ok",rgbok,"depth",depth)
    print(" action_expert",dict(sorted(ae.items())),"executed",dict(sorted(ax.items())))
    print(" stop_requested",sr,"stop_expert",se,"near_goal",near,"bearing",dict(sorted(bearing.items())))
    print(" instr types",dict(types),"lang",dict(lang),"ep len min/med/max",min(lens),sorted(lens)[len(lens)//2],max(lens),"budget min/med/max",min(budgets),sorted(budgets)[len(budgets)//2],max(budgets))

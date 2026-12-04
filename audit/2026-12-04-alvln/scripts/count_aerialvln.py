import json,sys,os,collections,re,gc
CJK=re.compile(r'[一-鿿]')
for p in sys.argv[1:]:
    print("="*90); print(p, os.path.getsize(p))
    d=json.load(open(p,encoding='utf-8'))
    eps=d["episodes"]; print("episodes",len(eps))
    sc=set(); tr=set(); acts=collections.Counter(); alen=[]; plen=[]
    lang=collections.Counter(); cjk=0; nonascii=0; stop=0; goals_n=collections.Counter()
    act_per_ep=collections.Counter()
    for e in eps:
        sc.add(e["scene_id"]); tr.add(e["trajectory_id"]); goals_n[len(e.get("goals",[]))]+=1
        ins=e.get("instruction",{}); txt=ins.get("instruction_text","") if isinstance(ins,dict) else str(ins)
        if CJK.search(txt): cjk+=1
        if any(ord(c)>127 for c in txt): nonascii+=1
        lang["en" if not CJK.search(txt) else "zh"]+=1
        a=e.get("actions",[]); alen.append(len(a)); plen.append(len(e.get("reference_path",[])))
        has0=False
        for x in a:
            acts[int(x)]+=1
            if int(x)==0: has0=True
        if has0: stop+=1
        act_per_ep[len(a)]+=1
    import statistics as st
    print("scenes",len(sc),"trajectories",len(tr))
    print("goals per ep",goals_n)
    print("lang",lang,"cjk",cjk,"nonascii",nonascii)
    print("actions",dict(sorted(acts.items())),"eps with STOP",stop)
    print("action len min/med/mean/max",min(alen),st.median(alen),round(st.mean(alen),1),max(alen))
    print("path len min/med/mean/max",min(plen),st.median(plen),round(st.mean(plen),1),max(plen))
    print("unique action seq lengths",len(act_per_ep))
    del d,eps; gc.collect()

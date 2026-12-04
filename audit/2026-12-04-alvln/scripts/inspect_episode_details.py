import json, sys, os, collections

def load(p):
    with open(p, encoding="utf-8") as f: return json.load(f)

def aerial(p, n=2):
    d=load(p); eps=d["episodes"]
    print("="*90); print("AerialVLN", p); print("episodes", len(eps))
    print("ep key union:", sorted(set().union(*[set(e.keys()) for e in eps])))
    ac=collections.Counter(); langs=collections.Counter(); plens=[]; alens=[]
    for e in eps:
        ins=e.get("instruction",{})
        txt=ins.get("instruction_text","") if isinstance(ins,dict) else str(ins)
        langs["nonascii" if any(ord(c)>127 for c in txt) else "ascii"]+=1
        plens.append(len(e.get("reference_path",[])))
        acts=e.get("actions")
        if isinstance(acts,list):
            alens.append(len(acts))
            for a in acts:
                ac[str(a)[:40]]+=1
    print("instruction lang:", langs)
    print("reference_path len min/med/max:", min(plens), sorted(plens)[len(plens)//2], max(plens))
    print("actions list lens min/med/max:", (min(alens), sorted(alens)[len(alens)//2], max(alens)) if alens else None)
    print("action value top:", ac.most_common(12))
    e=eps[0]
    print("sample actions[:20]:", json.dumps(e.get("actions",[])[:20], ensure_ascii=False))
    print("sample goals:", json.dumps(e.get("goals"), ensure_ascii=False)[:300])
    print("sample ref path head:", json.dumps(e.get("reference_path",[])[:3], ensure_ascii=False)[:300])
    print("sample ref path tail:", json.dumps(e.get("reference_path",[])[-3:], ensure_ascii=False)[:300])

def sage(p):
    d=load(p); sc=d["scenes"][0]; samples=sc["samples"]
    print("="*90); print("SAGE3D", p); print("scenes",len(d["scenes"]),"samples",len(samples))
    print("sample keys:", list(samples[0].keys()))
    s=samples[0]
    for k,v in s.items():
        if isinstance(v,list): print(f"  {k}: list len {len(v)}; item0={json.dumps(v[0],ensure_ascii=False)[:400] if v else None}")
        else: print(f"  {k}: {json.dumps(v,ensure_ascii=False)[:300]}")
    types=collections.Counter(); langs=collections.Counter(); nins=0; npts=[]
    for s in samples:
        npts.append(len(s.get("points",[])))
        for ins in s.get("instructions",[]):
            nins+=1; types[ins.get("instruction_type")]+=1
            t=ins.get("generated_instruction","")
            langs["nonascii" if any(ord(c)>127 for c in t) else "ascii"]+=1
    print("instructions total",nins,"types",types.most_common())
    print("lang",langs)
    print("points len min/med/max", min(npts), sorted(npts)[len(npts)//2], max(npts))

def wander(p):
    d=load(p); eps=d["episodes"]
    print("="*90); print("Wanderland",p,"episodes",len(eps))
    print("ep keys:", sorted(set().union(*[set(e.keys()) for e in eps])))
    print("sample gt_steps:", json.dumps(eps[0].get("gt_steps"), ensure_ascii=False)[:500])
    print("langs:", collections.Counter("nonascii" if any(ord(c)>127 for c in e.get("instruction","")) else "ascii" for e in eps))

if __name__=="__main__":
    what=sys.argv[1]; p=sys.argv[2]
    {"aerial":aerial,"sage":sage,"wander":wander}[what](p)

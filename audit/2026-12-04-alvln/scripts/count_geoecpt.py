import numpy as np,os,sys,collections
root=sys.argv[1]; n=0; frames=0; acts=collections.Counter(); stop_eps=0; no_stop=0; per=[]
for env in sorted(os.listdir(root)):
    p=os.path.join(root,env)
    if not os.path.isdir(p): continue
    for f in os.listdir(p):
        if not f.endswith('.npz'): continue
        z=np.load(os.path.join(p,f),allow_pickle=True); n+=1
        a=z['actions'].reshape(-1); frames+=len(a); per.append(len(a))
        for x in a: acts[int(x)]+=1
        if len(a) and int(a[-1])==0: stop_eps+=1
        else: no_stop+=1
print("npz",n,"frames",frames,"min/med/max",min(per),sorted(per)[len(per)//2],max(per))
print("actions",dict(sorted(acts.items())))
print("ends_with_STOP",stop_eps,"no_final_STOP",no_stop)

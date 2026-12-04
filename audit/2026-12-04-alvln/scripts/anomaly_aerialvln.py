import json,sys,collections,re
p=sys.argv[1]; d=json.load(open(p,encoding='utf-8')); eps=d["episodes"]
midstop=[]; multi0=[]; bad=[]; short=[]; bad_examples=[]; nonascii=[]
for e in eps:
    a=[int(x) for x in e.get("actions",[])]
    z=[i for i,x in enumerate(a) if x==0]
    if z and z!=[len(a)-1]:
        (midstop if z else []).append((e["episode_id"],z[:5],len(a)))
    if len(z)>1: multi0.append((e["episode_id"],len(z)))
    if any(x>7 for x in a):
        bad.append(e["episode_id"])
        if len(bad_examples)<5: bad_examples.append((e["episode_id"],[(i,x) for i,x in enumerate(a) if x>7],len(a),e.get("scene_id")))
    if len(a)<=5: short.append((e["episode_id"],len(a)))
    ins=e.get("instruction",{}).get("instruction_text","")
    if any(ord(c)>127 for c in ins) and len(nonascii)<3:
        nonascii.append((e["episode_id"],[(c,hex(ord(c))) for c in ins if ord(c)>127][:10]))
print("episodes",len(eps))
print("mid/final stop anomalies (0 not only at end):",len(midstop),midstop[:10])
print("episodes with >1 STOP:",len(multi0),multi0[:10])
print("episodes with action>7:",len(bad),bad_examples)
print("episodes len<=5:",len(short),short[:20])
print("nonascii instr examples:",nonascii)

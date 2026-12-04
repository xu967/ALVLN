import json,sys,os,collections,re
CJK=re.compile(r'[一-鿿]')
tot_s=tot_i=tot_p=0
for p in sys.argv[1:]:
    d=json.load(open(p,encoding='utf-8'))
    scenes=d.get("scenes",[])
    ns=sum(len(s.get("samples",[])) for s in scenes)
    ni=sum(len(x.get("instructions",[])) for s in scenes for x in s.get("samples",[]))
    npts=sum(len(x.get("points",[])) for s in scenes for x in s.get("samples",[]))
    act=sum(1 for s in scenes for x in s.get("samples",[]) for pt in x.get("points",[]) if pt.get("action"))
    cam=sum(1 for s in scenes for x in s.get("samples",[]) for pt in x.get("points",[]) if pt.get("camera_images"))
    cjk=sum(1 for s in scenes for x in s.get("samples",[]) for ins in x.get("instructions",[]) if CJK.search(ins.get("generated_instruction","")))
    types=collections.Counter(ins.get("instruction_type") for s in scenes for x in s.get("samples",[]) for ins in x.get("instructions",[]))
    lens=[len(x.get("points",[])) for s in scenes for x in s.get("samples",[])]
    print(os.path.basename(p),"scenes",len(scenes),"samples",ns,"instr",ni,"points",npts,"pts_with_action",act,"pts_with_camera",cam,"cjk_instr",cjk,"ptlen min/med/max",min(lens),sorted(lens)[len(lens)//2],max(lens))
    print("  types",dict(types))
    tot_s+=ns; tot_i+=ni; tot_p+=npts
print("TOTAL samples",tot_s,"instructions",tot_i,"points",tot_p)

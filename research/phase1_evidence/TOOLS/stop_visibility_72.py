#!/usr/bin/env python3
"""FOV visibility screen for all 72 STOP positives (train 59 + val 13)."""
import json, math, os
from pathlib import Path
D = Path('/root/rivermind-data/uav_rgb/t5-640-batch-20261204-0205')
LAB = {
 'sage3d_839992': Path('/root/rivermind-data/uav_rgb/pubdata/sage3d/interiorgs_labels/0107_839992/labels.json'),
 'sage3d_840139': Path('/root/rivermind-data/uav_rgb/pubdata/sage3d/interiorgs_labels/0199_840139/labels.json'),
 'sage3d_841012': Path('/root/rivermind-data/uav_rgb/pubdata/sage3d/interiorgs_labels/0247_841012/labels.json'),
 'sage3d_841150': Path('/root/rivermind-data/uav_rgb/pubdata/sage3d/interiorgs_labels/0590_841150/labels.json'),
}
TYPE = {'track_light':'Track Light','downlights':'downlights','decorative_painting':'decorative painting',
 'wall_design':'Wall design','bulkhead':'bulkhead','box':'box','decorative_pendant':'Decorative pendant',
 'shelf':'shelf','display_stand':'Display stand','display_cabinet':'Display cabinet','cabinet':'cabinet',
 'book':'book','storage_rack':'Storage rack','container':'container','ball':'ball','bath_heater':'bath heater',
 'bed':'bed','body_pillow':'body pillow','canned_food':'canned food','carpet':'carpet','ceiling_lamp':'ceiling lamp',
 'chair':'chair','chandelier':'chandelier','clothes':'clothes','curtain':'curtain','dining_table':'dining table',
 'dishwasher':'dishwasher','e_reader':'e-reader','flat_panel_light':'flat panel light','ice_cubes':'ice cubes',
 'knife':'knife','landscape_plants':'landscape plants','multi_person_sofa':'multi person sofa','nut':'nut',
 'ornament':'ornament','other':'other','partition':'partition','pet_nest':'pet nest','pillow':'pillow',
 'plant':'plant','red_wine_glass':'red wine glass','refrigerator':'refrigerator','sandalwood':'sandalwood',
 'scarf':'scarf','shower_room':'shower room','slippers':'slippers','stool':'stool','teatable':'tea table',
 'vase':'vase','wall':'wall','wardrobe':'wardrobe','wine':'wine'}

def w2n(p,m):
 x,y,z=p; return (m[0][0]*x+m[0][1]*y+m[0][2]*z+m[0][3], m[1][0]*x+m[1][1]*y+m[1][2]*z+m[1][3], m[2][0]*x+m[2][1]*y+m[2][2]*z+m[2][3])
def sample(box,n=7):
 xs=[q['x'] for q in box]; ys=[q['y'] for q in box]; zs=[q['z'] for q in box]
 out=[]
 for i in range(n):
  x=min(xs)+(max(xs)-min(xs))*i/(n-1)
  for j in range(n):
   y=min(ys)+(max(ys)-min(ys))*j/(n-1)
   for k in range(n):
    z=min(zs)+(max(zs)-min(zs))*k/(n-1)
    out.append((x,y,z))
 return out

def main():
 labels={k:json.loads(v.read_text()) for k,v in LAB.items()}
 scene_cache={}
 out=[]
 for split,expected in [('collect_train','train'),('collect_val','val')]:
  for mp in sorted((D/split).glob('*/*/episode_manifest.json')):
   man=json.loads(mp.read_text()); ep=mp.parent; scene=man['scene']['name']; wp=man['waypoint']
   # scene geometry and labels
   sp=ep/'scene.json'; scene_data=json.loads(sp.read_text()); mat=scene_data['nav_to_world']
   # labels for scene
   labs=labels.get(scene, [])
   rows=[json.loads(l) for l in (ep/'actions.jsonl').open() if l.strip()]
   for i,r in enumerate(rows):
    if not r.get('stop_requested'): continue
    pose=r['pose_before']; yaw=float(r['yaw_before']); goal=man['vln'].get('goal_object','')
    prefix=goal.rsplit('_',1)[0]; want=TYPE.get(prefix)
    cands=[]
    for o in labs:
     if want and 'bounding_box' in o and str(o.get('label','')).casefold()==want.casefold():
      pts=[w2n((q['x'],q['y'],q['z']),mat) for q in o['bounding_box']]
      cx=sum(p[0] for p in pts)/len(pts); cy=sum(p[1] for p in pts)/len(pts)
      cands.append((math.hypot(cx-wp['x'],cy-wp['y']),o.get('ins_id'),pts))
    cands.sort(key=lambda x:x[0])
    if cands:
     _,ins,pts=cands[0]; samples=sample([{'x':p[0],'y':p[1],'z':p[2]} for p in pts])
     inside=0
     for x,y,z in samples:
      br=math.degrees(math.atan2(y-pose['y'],x-pose['x'])); rel=(br-yaw+180)%360-180
      el=math.degrees(math.atan2(z-pose['z'],max(math.hypot(x-pose['x'],y-pose['y']),1e-9)))
      if abs(rel)<=30 and abs(el)<=30: inside+=1
     any_in=inside>0
    else:
     ins=None; inside=0; any_in=None
    out.append({'split':expected,'scene':scene,'key':f"{scene}/{man['route']['name']}_{man['vln']['instruction_index']}",
                'goal_object':goal,'label_type':want,'step':i,'distance_m':round(math.hypot(pose['x']-wp['x'],pose['y']-wp['y']),4),
                'matched_label_ins_id':ins,'fov_inside_points':inside,'fov_total_points':343,
                'any_bbox_point_in_fov':any_in})
 result={'n_positives':len(out),'counts':{},'by_split':{},'positives':out,
         'caveat':'nearest same-type bbox; not verified instance identity; level 60x60 FOV; train scenes labels from InteriorGS'}
 from collections import Counter,defaultdict
 cnt=Counter('out' if x['any_bbox_point_in_fov'] is False else 'in' if x['any_bbox_point_in_fov'] else 'unknown' for x in out)
 result['counts']=dict(cnt)
 for split in ('train','val'):
  rs=[x for x in out if x['split']==split]
  result['by_split'][split]={'n':len(rs),'out':sum(1 for x in rs if x['any_bbox_point_in_fov'] is False),
   'in':sum(1 for x in rs if x['any_bbox_point_in_fov'] is True),'unknown':sum(1 for x in rs if x['any_bbox_point_in_fov'] is None)}
 print(json.dumps({k:v for k,v in result.items() if k!='positives'},indent=2,ensure_ascii=False))
 Path('/root/claude-code-backup-20261028/audit-2026-12-04-alvln/STATISTICS/stop_visibility_72.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=='__main__': main()

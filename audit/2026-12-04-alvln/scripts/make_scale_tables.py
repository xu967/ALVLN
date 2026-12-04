#!/usr/bin/env python3
"""Write compact original-vs-training scale tables from the inventory and experiment facts."""
import csv, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
out = ROOT / 'STATISTICS'
out.mkdir(exist_ok=True)
rows = [
    # dataset, split, episodes, frames_or_steps, role, source_path
    ('t5-full-1155', 'train', 463, 18520, 'procedural label-only; 0 RGB on disk', '/root/rivermind-data/uav_rgb/t5-full-1155/train'),
    ('t5-full-1155', 'val', 70, 2800, 'procedural label-only; 0 RGB on disk', '/root/rivermind-data/uav_rgb/t5-full-1155/val'),
    ('t5-full-1155', 'test', 66, 2640, 'sealed; metadata only', '/root/rivermind-data/uav_rgb/t5-full-1155/test'),
    ('t5-640-batch', 'train', 75, 7922, 'direct v1/v2 gradient updates; 640x640 RGB', '/root/rivermind-data/uav_rgb/t5-640-batch-20261204-0205/collect_train'),
    ('t5-640-batch', 'val', 15, 1019, 'direct v1/v2 early stopping/model selection; 640x640 RGB', '/root/rivermind-data/uav_rgb/t5-640-batch-20261204-0205/collect_val'),
    ('exp-m3 teacher', 'train', 75, 7922, 'source of t5-640 train (320x240)', '/root/rivermind-data/uav_rgb/exp-m3-retrain-20261202/s1_subgoal/collect_train'),
    ('exp-m3 teacher', 'val', 15, 1019, 'source of t5-640 val (320x240)', '/root/rivermind-data/uav_rgb/exp-m3-retrain-20261202/s1_subgoal/collect_val'),
    ('compass-v4', 'logical poses', 241000, 145000, '145k new JPEGs; 4 symlinked scenes to v3; 353k physical JPEGs total', '/root/rivermind-data/uav_rgb/datasets/compass-v4'),
    ('AerialVLN annotations', 'train', 16386, 0, 'annotations only; no RGB rendered', '/root/rivermind-data/uav_rgb/downloads/AerialVLN/train.json'),
    ('AerialVLN annotations', 'val_seen', 1818, 0, 'annotations only', '/root/rivermind-data/uav_rgb/downloads/AerialVLN/val_seen.json'),
    ('AerialVLN annotations', 'val_unseen', 2310, 0, 'annotations only', '/root/rivermind-data/uav_rgb/downloads/AerialVLN/val_unseen.json'),
    ('AerialVLN annotations', 'test', 0, 0, 'sealed; 3,548,819 B; contents not read', '/root/rivermind-data/uav_rgb/downloads/AerialVLN/test.json'),
    ('geoecpt compact_rgbd', 'train', 3255, 297907, 'AerialVLN-derived RGB-D; 1,464 trajectories', '/root/rivermind-data/geoecpt_vln/compact_rgbd'),
    ('geoecpt compact_rgbd', 'val_seen', 377, 45547, 'AerialVLN-derived RGB-D; 234 trajectories', '/root/rivermind-data/geoecpt_vln/compact_rgbd'),
    ('geoecpt compact_rgbd', 'val_unseen', 472, 41268, 'AerialVLN-derived RGB-D; 188 trajectories', '/root/rivermind-data/geoecpt_vln/compact_rgbd'),
    ('Wanderland raw', 'all', 36, 0, '2/335 scenes; 18 episodes each; no RGB frames in episodes.json', '/root/rivermind-data/uav_rgb/downloads/wanderland'),
    ('SAGE-3D VLN', 'train', 656, 12089, 'trajectories / instructions; 5 scenes train', '/root/rivermind-data/uav_rgb/pubdata/sage3d/vln'),
]
with (out/'dataset_scale.csv').open('w', newline='', encoding='utf-8') as f:
    w=csv.writer(f); w.writerow(['dataset','split','episodes_or_items','frames_or_steps','role','path'])
    w.writerows(rows)
train = {
  't5_640_train': {'episodes':75,'frames':7922,'stop_positive':59,'terminal':{'agent_stop':59,'budget_exhausted':10,'collision':6}},
  't5_640_val': {'episodes':15,'frames':1019,'stop_positive':13,'terminal':{'agent_stop':13,'budget_exhausted':2,'collision':0}},
  't5_full_train': {'episodes':463,'steps':18520,'images':0,'stop_field':False},
  't5_full_val': {'episodes':70,'steps':2800,'images':0,'stop_field':False},
  'v1_v2': {'train_episodes':75,'train_frames':7922,'val_episodes':15,'val_frames':1019,'train_instructions':75,'val_instructions':15,'sage_raw_instructions':12089,'fraction_sage_raw_used':0.00620399},
}
(out/'training_scale.json').write_text(json.dumps(train,indent=2,ensure_ascii=False)+'\n')
print('wrote', out/'dataset_scale.csv', out/'training_scale.json')

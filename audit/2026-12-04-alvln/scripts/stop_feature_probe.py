#!/usr/bin/env python3
"""Frozen-DINO linear probe for the STOP distance shell.

Question: are the 1.0 m STOP-positive frames visually separable from nearby
negative frames using only a frozen image feature? Read-only; no training of the
policy, no data/model modification. Uses train for probe fitting and val as a
scene-held-out test. Also runs episode-grouped CV on train.
"""
import json, math, os, sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image

ROOT = Path('/root/claude-code-backup-20261028/code/uav_rgb')
DATA = Path('/root/rivermind-data/uav_rgb/t5-640-batch-20261204-0205')
OUT = Path('/root/claude-code-backup-20261028/audit-2026-12-04-alvln/STATISTICS/stop_probe')
DINO = Path('/root/rivermind-data/DINOv3_weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth')
sys.path.insert(0, str(ROOT))
from proto.dino_encoder import DinoV3Encoder

OUT.mkdir(parents=True, exist_ok=True)


def rows_for(split):
    out = []
    for mp in sorted((DATA/split).glob('*/*/episode_manifest.json')):
        man = json.loads(mp.read_text())
        wp = man['waypoint']; ep = mp.parent
        rows = [json.loads(l) for l in (ep/'actions.jsonl').open() if l.strip()]
        key = f"{man['scene']['name']}/{man['route']['name']}_{man['vln']['instruction_index']}"
        for i, r in enumerate(rows):
            p = r['pose_before']; d = math.hypot(p['x']-wp['x'], p['y']-wp['y'])
            out.append({
                'split': split, 'key': key, 'episode': str(ep), 'step': i, 'distance_m': d,
                'stop': bool(r.get('stop_requested')), 'frame': str(ep/r['frame']),
                'prior': i > 0,
            })
    return out


def candidates():
    train = rows_for('collect_train'); val = rows_for('collect_val')
    def build(rows):
        pos = [r for r in rows if r['stop']]
        band = [r for r in rows if (not r['stop']) and 1.0 < r['distance_m'] <= 1.2]
        prior = []
        for r in pos:
            e = [x for x in rows if x['episode'] == r['episode'] and x['step'] == r['step']-1]
            if e: prior.append(e[0])
        return pos, band, prior
    return (train, build(train)), (val, build(val))


def load_feature(enc, paths, batch=8):
    feats = []
    for off in range(0, len(paths), batch):
        imgs = []
        for p in paths[off:off+batch]:
            with Image.open(p) as im:
                a = np.asarray(im.convert('RGB'), dtype=np.uint8)
            imgs.append(torch.from_numpy(a).permute(2, 0, 1))
        x = torch.stack(imgs)
        tok, _ = enc.encode(x)
        feats.append(tok.mean(1).float().cpu())
    return torch.cat(feats, 0).numpy()


def auc(y, s):
    y = np.asarray(y); s = np.asarray(s)
    pos = s[y == 1]; neg = s[y == 0]
    if not len(pos) or not len(neg): return None
    # rank AUC with ties handled by average ranks
    order = np.argsort(s, kind='mergesort'); ranks = np.empty_like(order, dtype=np.float64)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s[order[j]] == s[order[i]]: j += 1
        ranks[order[i:j]] = (i + j - 1) / 2.0 + 1.0
        i = j
    return float((ranks[y == 1].sum() - len(pos)*(len(pos)+1)/2.0) / (len(pos)*len(neg)))


def ap(y, s):
    y = np.asarray(y); s = np.asarray(s)
    if not y.sum(): return None
    order = np.argsort(-s, kind='mergesort'); y = y[order]; s = s[order]
    tp = 0; seen = 0; total = 0.0; i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s[j] == s[i]: j += 1
        gp = int(y[i:j].sum()); tp += gp; seen += j-i
        total += gp / y.sum() * (tp/seen)
        i = j
    return float(total)


def fit_probe(Xtr, ytr, Xte, yte):
    mu = Xtr.mean(0, keepdims=True); sd = Xtr.std(0, keepdims=True) + 1e-6
    Xtr = (Xtr-mu)/sd; Xte = (Xte-mu)/sd
    torch.manual_seed(0)
    model = torch.nn.Linear(Xtr.shape[1], 1)
    opt = torch.optim.AdamW(model.parameters(), lr=0.05, weight_decay=1e-3)
    x = torch.from_numpy(Xtr).float(); y = torch.from_numpy(ytr.astype(np.float32)).reshape(-1,1)
    pw = torch.tensor([(len(y)-y.sum()) / max(float(y.sum()), 1.0)])
    for _ in range(400):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x), y, pos_weight=pw)
        loss.backward(); opt.step()
    with torch.no_grad():
        score = model(torch.from_numpy(Xte).float()).squeeze(-1).numpy()
    pred = (1/(1+np.exp(-score)) >= 0.5).astype(int)
    return {'n_train': int(len(ytr)), 'n_test': int(len(yte)),
            'pos_train': int(ytr.sum()), 'pos_test': int(yte.sum()),
            'auc': auc(yte, score), 'ap': ap(yte, score),
            'accuracy': float((pred == yte).mean()),
            'tp': int(((pred==1)&(yte==1)).sum()), 'fp': int(((pred==1)&(yte==0)).sum()),
            'fn': int(((pred==0)&(yte==1)).sum()), 'tn': int(((pred==0)&(yte==0)).sum()),
            'score_pos_mean': float(score[yte==1].mean()) if (yte==1).any() else None,
            'score_neg_mean': float(score[yte==0].mean()) if (yte==0).any() else None,
            'scores': score.tolist()}


def group_cv(X, y, groups, folds=5):
    order = sorted(set(groups)); fold_of = {g: i % folds for i, g in enumerate(order)}
    scores = np.zeros(len(y)); pred = np.zeros(len(y), dtype=int)
    for f in range(folds):
        tr = np.array([fold_of[g] != f for g in groups]); te = ~tr
        if tr.sum() == 0 or te.sum() == 0: continue
        r = fit_probe(X[tr], y[tr], X[te], y[te])
        scores[te] = r['scores']; pred[te] = (np.array(r['scores']) >= 0)
    return {'folds': folds, 'n': int(len(y)), 'pos': int(y.sum()),
            'auc': auc(y, scores), 'ap': ap(y, scores),
            'accuracy': float((pred == y).mean()),
            'tp': int(((pred==1)&(y==1)).sum()), 'fp': int(((pred==1)&(y==0)).sum()),
            'fn': int(((pred==0)&(y==1)).sum()), 'tn': int(((pred==0)&(y==0)).sum())}


def main():
    (train_rows, (tr_pos, tr_band, tr_prior)), (val_rows, (va_pos, va_band, va_prior)) = candidates()
    uniq = {}
    for r in tr_pos+tr_band+tr_prior+va_pos+va_band+va_prior:
        uniq[r['frame']] = r
    paths = list(uniq)
    print(f'[probe] unique frames={len(paths)} train_pos={len(tr_pos)} train_band={len(tr_band)} train_prior={len(tr_prior)} val_pos={len(va_pos)} val_band={len(va_band)} val_prior={len(va_prior)}', flush=True)
    enc = DinoV3Encoder(weights_path=str(DINO), device='cuda', dtype='bfloat16')
    feats = load_feature(enc, paths)
    idx = {p: i for i, p in enumerate(paths)}
    def xy(rs):
        X = np.stack([feats[idx[r['frame']]] for r in rs])
        y = np.array([1 if r['stop'] else 0 for r in rs], dtype=np.int64)
        g = np.array([r['key'] for r in rs])
        return X, y, g
    results = {}
    # 1) band negatives: fit on train, test on val
    Xtr, ytr, gtr = xy(tr_pos+tr_band); Xte, yte, gte = xy(va_pos+va_band)
    results['band_holdout'] = fit_probe(Xtr, ytr, Xte, yte)
    results['band_group_cv'] = group_cv(Xtr, ytr, gtr)
    # 2) paired previous frame: positives vs immediately previous frame
    trp = [(p, prior) for p in tr_pos for prior in tr_prior if prior['episode']==p['episode'] and prior['step']==p['step']-1]
    vap = [(p, prior) for p in va_pos for prior in va_prior if prior['episode']==p['episode'] and prior['step']==p['step']-1]
    trr = [x for pair in trp for x in pair]; vrr = [x for pair in vap for x in pair]
    Xtr, ytr, gtr = xy(trr); Xte, yte, gte = xy(vrr)
    results['paired_holdout'] = fit_probe(Xtr, ytr, Xte, yte)
    results['paired_group_cv'] = group_cv(Xtr, ytr, gtr)
    results['counts'] = {'train_pos':len(tr_pos),'train_band':len(tr_band),'train_pairs':len(trp),
                         'val_pos':len(va_pos),'val_band':len(va_band),'val_pairs':len(vap),
                         'unique_frames':len(paths)}
    results['note'] = 'Frozen DINO mean patch feature -> linear logistic probe; train=t5-640 collect_train, test=collect_val; labels are distance/stop_requested, not visual annotations.'
    (OUT/'probe_results.json').write_text(json.dumps(results,indent=2,ensure_ascii=False))
    print(json.dumps({k:{kk:vv for kk,vv in v.items() if kk not in ('scores',)} if isinstance(v,dict) else v for k,v in results.items() if k!='counts'},indent=2,ensure_ascii=False))

if __name__ == '__main__': main()

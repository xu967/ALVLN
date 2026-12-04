#!/usr/bin/env python3
"""Render one Markdown report per dataset record from DATASET_INVENTORY.json."""
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
data = json.loads((ROOT / 'DATASET_INVENTORY.json').read_text())
out = ROOT / 'DATASET_REPORTS'
out.mkdir(exist_ok=True)

def slug(s):
    s = re.sub(r'[^A-Za-z0-9._-]+', '-', s).strip('-').lower()
    return s or 'dataset'

def fmt(v):
    if isinstance(v, (dict, list)):
        return json.dumps(v, ensure_ascii=False, indent=2)
    return str(v)

lines = ['# DATASET_REPORTS 索引', '',
         f'由 `DATASET_INVENTORY.json` 生成；共 {len(data["datasets"])} 条记录 / {len(data["dataset_families"])} 个家族。',
         '每条报告只使用盘点事实，不把缺失值填零。', '',
         '| # | 家族 | 数据集 | 大小 | 封存 | 报告 |', '|---:|---|---|---:|---|---|']
for i, d in enumerate(data['datasets'], 1):
    fn = f'{i:02d}_{slug(d["name"])}.md'
    lines.append(f'| {i} | {d.get("family")} | {d.get("name")} | {d.get("size_human")} | {d.get("sealed")} | [{fn}]({fn}) |')
    r = [f'# {d.get("name")}', '',
         f'- 家族：`{d.get("family")}`',
         f'- 绝对路径：`{d.get("path")}`',
         f'- 证据等级：`{d.get("confidence")}`；封存：`{d.get("sealed")}`',
         f'- 类型：{d.get("kind")}',
         f'- 来源：{d.get("source")}',
         f'- 版本/schema：{d.get("version_schema")}',
         f'- 许可：{d.get("license")}',
         f'- 大小：{d.get("size_human")}（{d.get("size_bytes")} B，逻辑大小）',
         '', '## splits / counts', '', '```json', fmt(d.get('splits')), '```', '',
         '```json', fmt(d.get('counts')), '```', '', '## 格式', '', str(d.get('format')), '',
         '## 来源与历史使用', '', str(d.get('provenance')), '',
         '使用方：', *[f'- `{u}`' for u in (d.get('used_by') or [])], '',
         '## 关联与未知', '', 'related:', '', '```json', fmt(d.get('related')), '```', '',
         'unknowns:', '', *[f'- {u}' for u in (d.get('unknowns') or [])], '',
         '## 复现/核验', '',
         '```bash',
         f'test -e {json.dumps(d.get("path"))} && echo exists',
         f'du -sh {json.dumps(d.get("path"))}',
         '# 只读；封存 test 不读样本',
         '```', '',
         '## 异常提示', '',
         '- 本报告的数字来自 `DATASET_INVENTORY.json`；若为派生集/子集，不能单独当作独立来源。',
         '- 封存项只记录存在性/聚合元数据，不读样本、不导出、不调参。']
    (out / fn).write_text('\n'.join(r) + '\n')

(out / 'README.md').write_text('\n'.join(lines) + '\n')
print('wrote', len(data['datasets']), 'reports to', out)

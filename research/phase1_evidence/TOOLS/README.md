# TOOLS

| 文件 | 用途 | 是否运行 |
|---|---|---|
| `verify_manifest.py` | 逐文件核对 `MANIFEST.json` 的字节数与 SHA-256 | 可运行，只读 |
| `d2_stop_scores.py` | D2 checkpoint 的 val 逐帧 STOP/动作 + task73 重放；本包 `STOP_EVIDENCE/d2_probe.json` 的来源 | 需 GPU/CUDA；已运行 |
| `stop_feature_probe.py` | 冻结 DINO 均值特征线性探针；本包 `probe_results.json` 的来源 | 需 GPU；已运行 |
| `stop_visibility_72.py` | 72 个 STOP 正例的最近同类 bbox FOV 筛查 | 需 CPU/Pillow；已运行 |
| `replay_task73_memory.py` | task73 75 帧的 v1 carry/reset16/reset_each 重放 | 需 GPU；已运行 |

脚本只读原始数据/模型；输出应写到独立目录。`d2_stop_scores.py` 里写死了 D2 checkpoint，若要导出 v1/v2 per-step，把 `CKPT` 换成对应 `best.pt`，并保持 16 帧 chunk/清零 GRU 的验证协议。不要训练、不要改阈值。

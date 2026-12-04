#!/usr/bin/env python3
"""生成动作链路图（SVG + Mermaid）。只写 work/action/。"""
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parent
LANE = {"train": "#e8f1fb", "loop": "#eaf7ec", "exec": "#fff4e5", "uart": "#f3ecfa"}
COL = {"train": "#2b6cb0", "loop": "#2f855a", "exec": "#b7791f", "uart": "#6b46c1",
       "warn": "#c53030"}


def box(x, y, w, h, title, lines, lane, warn=False):
    fill = "#fff5f5" if warn else LANE[lane]
    stroke = COL["warn"] if warn else COL[lane]
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" fill="{fill}" '
           f'stroke="{stroke}" stroke-width="2"/>',
           f'<text x="{x + 10}" y="{y + 21}" font-family="DejaVu Sans Mono, monospace" '
           f'font-size="14" font-weight="bold" fill="{stroke}">{escape(title)}</text>']
    for index, line in enumerate(lines):
        out.append(f'<text x="{x + 10}" y="{y + 40 + index * 15}" '
                   f'font-family="DejaVu Sans Mono, monospace" font-size="11.5" fill="#1a202c">'
                   f'{escape(line)}</text>')
    return "\n".join(out)


def arrow(points, label="", dashed=False, color="#4a5568"):
    d = f"M {points[0][0]} {points[0][1]} " + " ".join(f"L {x} {y}" for x, y in points[1:])
    dash = ' stroke-dasharray="7 5"' if dashed else ""
    out = [f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2"{dash} '
           f'marker-end="url(#arrow)"/>']
    if label:
        mid = points[len(points) // 2]
        out.append(f'<text x="{mid[0] + 6}" y="{mid[1] - 7}" font-family="DejaVu Sans Mono, monospace" '
                   f'font-size="11" fill="{color}">{escape(label)}</text>')
    return "\n".join(out)


def text(x, y, value, size=12, color="#1a202c", bold=False):
    weight = ' font-weight="bold"' if bold else ""
    return (f'<text x="{x}" y="{y}" font-family="DejaVu Sans Mono, monospace" font-size="{size}"'
            f'{weight} fill="{color}">{escape(value)}</text>')


boxes = []
arrows = []
# ---------------- Row 1: 采集 / 训练标签 ----------------
y1 = 74
boxes += [
    box(20, y1, 250, 100, "专家 / 教师枚举", [
        "planner.py:20",
        "0 SAFE_NEUTRAL, 1 FORWARD_SLOW",
        "2 YAW_LEFT, 3 YAW_RIGHT",
        "OccAstarTeacher.__call__ L419-468",
    ], "train"),
    box(310, y1, 290, 100, "collect_3dgs.run_episode", [
        "L530 action, infer_ms = policy(...)",
        "L541-542 expert = policy.last_expert",
        "  (Dagger) / action (teacher, direct_dino)",
        "L546 dyn.step(action, hold_s)",
    ], "train"),
    box(640, y1, 300, 100, "actions.jsonl 每步", [
        "L577 action_expert  (训练标签)",
        "L578 action_executed (实际执行)",
        "L590 frame / L598 sim_dt=hold",
        "L657 finally 落盘",
    ], "train"),
    box(980, y1, 310, 100, "train_direct_vln.py", [
        "L207-225 scan_episodes",
        "L216 label = row['action_expert']",
        "L225 stop = row['stop_requested']",
        "L314-347 clip 16 / stride 8",
    ], "train"),
    box(1330, y1, 300, 100, "DirectVLN 监督输出", [
        "direct_vln.py:37 四类动作名",
        "L301-302 action_logits[4], stop_logit[1]",
        "L350-371 CE(4类) + BCE(stop)",
        "L312-330 act(): softmax argmax",
    ], "train"),
]
arrows += [
    arrow([(270, y1 + 50), (310, y1 + 50)]),
    arrow([(600, y1 + 50), (640, y1 + 50)]),
    arrow([(940, y1 + 50), (980, y1 + 50)]),
    arrow([(1290, y1 + 50), (1330, y1 + 50)]),
]
# ---------------- Row 2: 闭环推理 / 预测 / 选择 ----------------
y2 = 294
boxes += [
    box(20, y2, 250, 110, "机载 RGB 当前帧", [
        "g splat 640x640 HFOV 60°",
        "collect_3dgs L510-521",
        "渲染后立即 policy(rgb,...)",
        "rgb_%05d.png / frame_quality",
    ], "loop"),
    box(310, y2, 300, 110, "DirectDinoAdapter.step", [
        "direct_dino_adapter.py L57-94",
        "单帧 RGB + instruction + hidden",
        "L73 model.act(...)；无深度/位姿/目标",
        "L80-83 trace 记录（当前版本）",
    ], "loop"),
    box(650, y2, 250, 110, "predicted action", [
        "4 类 argmax：L90-94",
        "action_code = ACTION_TO_CODE[name]",
        "stop: sigmoid>=0.5 → SAFE 0 L86-89",
        "trace: action_name/action_code",
    ], "loop"),
    box(940, y2, 270, 110, "selected action", [
        "run_vln.py L112-126",
        "DirectDinoEpisodePolicy.__call__",
        "return result.action_code",
        "无深度避障 / 无 yaw 滞回",
    ], "loop"),
    box(1250, y2, 240, 110, "STOP 门", [
        "stop_requested?",
        "否 → selected code (0..3)",
        "是 → collect_3dgs L532-537",
        "   action = SAFE_NEUTRAL(0)",
    ], "loop"),
]
arrows += [
    arrow([(270, y2 + 55), (310, y2 + 55)]),
    arrow([(610, y2 + 55), (650, y2 + 55)]),
    arrow([(900, y2 + 55), (940, y2 + 55)]),
    arrow([(1210, y2 + 55), (1250, y2 + 55)]),
]
# ---------------- Row 3: 执行 / 飞控确认 / 记录 ----------------
y3 = 532
boxes += [
    box(20, y3, 250, 120, "executed action", [
        "传给 dyn.step 的整数",
        "actions.jsonl L578",
        "本 run: action_expert ==",
        "  action_executed（见红框）",
    ], "exec"),
    box(310, y3, 300, 120, "CfSitlDynamics.step", [
        "dynamics.py L254-290",
        "L269 act(until_s = t+dt+0.5ms)",
        "每 1 ms tick；L278-285 trace",
        "L288 yaw_rate = Δyaw/dt",
    ], "exec"),
    box(650, y3, 330, 120, "cf_sitl_proc 执行器", [
        "executor.c L190-199; cf_sitl.h L9-11",
        "0 SAFE: 原地位置保持",
        "1 FORWARD: 机体系 +x 0.3 m/s",
        "2 YAW_LEFT: +0.6 rad/s（绕 +z）",
        "3 YAW_RIGHT: −0.6 rad/s",
    ], "exec"),
    box(1020, y3, 270, 120, "飞控确认（仿真）", [
        "trace.jsonl：75 窗口 × 5 样本",
        "每窗口 action == executed",
        "exec_state=3 (ACTING) 375/375",
        "action=-1 样本 0/375",
    ], "exec"),
    box(1330, y3, 300, 120, "评估 / 记录", [
        "vln_eval.json + episodes.jsonl",
        "switches 40 / reversals 40",
        "SR 0/1, NE 4.5769 m",
        "vln.py L355-380 指标定义",
    ], "exec"),
]
arrows += [
    arrow([(270, y3 + 60), (310, y3 + 60)]),
    arrow([(610, y3 + 60), (650, y3 + 60)]),
    arrow([(980, y3 + 60), (1020, y3 + 60)]),
    arrow([(1290, y3 + 60), (1330, y3 + 60)]),
    # 闭环反馈：执行后的下一帧
    arrow([(490, y3 + 120), (490, y3 + 155), (285, y3 + 155), (285, y2 + 55), (270, y2 + 55)],
          "下一帧（同步：渲染→决策→step）", dashed=True, color="#2f855a"),
]
# STOP 门到 executed：是/否
arrows += [
    arrow([(1370, y2 + 110), (1370, 505), (145, 505), (145, y3)], "STOP→SAFE 0 / 否则 code",
          color="#b7791f"),
]
# ---------------- Row 4: UART 旁路（未接入） ----------------
y4 = 748
boxes += [
    box(20, y4, 320, 105, "UART 发送（占位）", [
        "uart_action.py L220-258",
        "wire = action_encoding[action] L224-225",
        "config: [0,1,2,3]（identity）",
        "ttl 300 ms / duration 950 ms",
    ], "uart"),
    box(380, y4, 300, 105, "帧编码 / 串口", [
        "magic aa55 + seq + action + hb",
        "+ ttl + duration + crc16",
        "placeholder=true；未在固件验证",
        "L369-440 流循环；L421-426 超时 SAFE",
    ], "uart"),
    box(720, y4, 330, 105, "UART 接收参考状态机", [
        "uart_codec.py L193-198 decode wire→id",
        "L269-302 校验/判新/更新动作",
        "L200-219 ttl/duration 到期回 SAFE",
        "心跳只续链路，不改动作",
    ], "uart"),
    box(1090, y4, 540, 105, "与本次闭环的关系（重要）", [
        "本次 75 步实验走 cf_sitl_proc 管道，不经过 UART；UART 只是上真机的占位协议。",
        "UART 的 hold 语义（duration 950 ms）与仿真 hold_s=0.5 s 不同，不能混用。",
        "真机确认：当前没有；trace.jsonl 只是仿真执行器回报。",
    ], "uart", warn=True),
]
arrows += [
    arrow([(340, y4 + 52), (380, y4 + 52)]),
    arrow([(680, y4 + 52), (720, y4 + 52)]),
    arrow([(1050, y4 + 52), (1090, y4 + 52)]),

]
# ---------------- 红框：两个已确认的元数据/日志风险 ----------------
ann = [
    box(20, 878, 820, 86, "风险 1：direct_dino 的 action_expert 是执行动作的别名", [
        "collect_3dgs.py L541-542：只有 DaggerPolicy 取 last_expert；policy.name=='student' 写 None；",
        "其余（包括 direct_dino / teacher / forward）把 action 写进 action_expert。",
        "因此本次 actions.jsonl 的 action_expert 不能当作教师标签；训练脚本 L216 只对采集数据成立。",
    ], "train", warn=True),
    box(860, 878, 820, 86, "风险 2：运行时 key 与源 episode 不一致", [
        "episodes.jsonl / episode_manifest.json：sage3d_839992/tr_1/0（instruction_index 0）",
        "fixture proof：episode_key=sage3d_839992/tr_1/1，source_instruction_index=1；WORKLOG 说 1→0 重映射",
        "对照专家轨迹要用 fixture proof 的 tr_1_1，不能用运行时显示 key。",
    ], "train", warn=True),
]

svg = f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="1680" height="985" viewBox="0 0 1680 985">
<defs><marker id="arrow" markerWidth="9" markerHeight="7" refX="8" refY="3.5" orient="auto">
<path d="M0,0 L9,3.5 L0,7 z" fill="#4a5568"/></marker></defs>
<rect width="1680" height="985" fill="white"/>
{text(20, 30, "ALVLN 动作链路：采集/训练标签 → 闭环推理/选择 → cf_sitl 执行/确认 → 记录（含 UART 旁路）", 17, "#1a202c", True)}
{text(20, 52, "行号对应 /root/claude-code-backup-20261028/code/uav_rgb；动作枚举均为 0=SAFE_NEUTRAL 1=FORWARD_SLOW 2=YAW_LEFT 3=YAW_RIGHT", 11.5, "#4a5568")}
<rect x="10" y="60" width="1660" height="126" rx="10" fill="#f7fafc" stroke="#cbd5e0"/>
{text(18, 72, "A. 采集 / 训练标签", 13, COL["train"], True)}
<rect x="10" y="280" width="1660" height="140" rx="10" fill="#f7fafc" stroke="#cbd5e0"/>
{text(18, 292, "B. 闭环推理 / 预测 / 选择", 13, COL["loop"], True)}
<rect x="10" y="518" width="1660" height="146" rx="10" fill="#f7fafc" stroke="#cbd5e0"/>
{text(18, 530, "C. 执行 / 飞控确认 / 记录", 13, COL["exec"], True)}
<rect x="10" y="734" width="1660" height="130" rx="10" fill="#f7fafc" stroke="#cbd5e0"/>
{text(18, 746, "D. UART 旁路（本次未接入）", 13, COL["uart"], True)}
{chr(10).join(boxes)}
{chr(10).join(arrows)}
{chr(10).join(ann)}
{text(760, 490, "UART 未接入本次闭环（仅上真机占位旁路）", 11.5, COL["uart"], True)}
</svg>
'''
(OUT / "action_chain.svg").write_text(svg, encoding="utf-8")

mermaid = '''flowchart TB
  subgraph A["A. 采集 / 训练标签"]
    A1["planner.OccAstarTeacher<br/>0 SAFE 1 FWD 2 LEFT 3 RIGHT<br/>planner.py:20, L419-468"]
    A2["collect_3dgs.run_episode<br/>L530 policy(); L541-542 expert; L546 dyn.step"]
    A3["actions.jsonl<br/>L577 action_expert / L578 action_executed"]
    A4["train_direct_vln.scan_episodes<br/>L216 label=action_expert; L225 stop"]
    A5["DirectVLN<br/>4 action logits + stop sigmoid<br/>direct_vln.py L301-302"]
    A1 -->|action| A2 -->|expert & executed| A3 -->|action_expert| A4 -->|frames+tokens| A5
  end
  subgraph B["B. 闭环推理 / 预测 / 选择"]
    B1["RGB 640x640 当前帧<br/>collect_3dgs L510-521"]
    B2["DirectDinoAdapter.step<br/>单帧+hidden; L57-94"]
    B3["predicted action<br/>argmax 4 类 L90-94"]
    B4["selected action<br/>DirectDinoEpisodePolicy L112-126"]
    B5{"STOP?"}
    B1 -->|rgb| B2 -->|logits| B3 -->|argmax| B4 -->|code| B5
  end
  subgraph C["C. 执行 / 飞控确认 / 记录"]
    C1["executed action<br/>actions.jsonl L578"]
    C2["CfSitlDynamics.step<br/>hold=0.5s; dynamics.py L254-290"]
    C3["cf_sitl_proc executor<br/>0 hold; 1 FWD 0.3m/s; 2 +0.6rad/s; 3 -0.6rad/s<br/>executor.c L190-199"]
    C4["trace.jsonl 飞控确认<br/>75窗口×5样本; action==executed"]
    C5["vln_eval / episodes.jsonl<br/>switches 40; reversals 40; SR 0/1"]
    C1 --> C2 --> C3 --> C4 --> C5
  end
  B5 -->|否: code| C1
  B5 -->|是: SAFE=0| C2
  C3 -.->|下一帧同步| B1
  subgraph D["D. UART 旁路（未接入本次闭环）"]
    D1["uart_action.encode_frame<br/>action_encoding[action]; L220-258"]
    D2["wire 0..3 + ttl 300ms + duration 950ms"]
    D3["uart_codec.UartReceiver<br/>decode L193-198; L269-302"]
    D1 --> D2 --> D3
  end
  D3 -.->|未接入| C2
  A5 -->|best.pt| B2
  R1["风险: direct_dino 的 action_expert 是 action_executed 的别名<br/>collect_3dgs L541-542"]:::warn
  R2["风险: 运行时 key tr_1/0 vs fixture 源 tr_1/1"]:::warn
  classDef warn fill:#fff5f5,stroke:#c53030,stroke-width:2px,color:#742a2a
'''
(OUT / "action_chain.mmd").write_text(mermaid, encoding="utf-8")
print("wrote", OUT / "action_chain.svg", OUT / "action_chain.mmd")

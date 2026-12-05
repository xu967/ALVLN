# A 线交接：语言理解对照

- 状态：完成。固定帧 6 个模型、29 条 episode、2,123 帧；闭环路径 5 条 episode、4 个条件、各 3 次。
- 结论：固定帧和闭环路径都没有证据表明模型按指令目标转向。固定帧上 V1 的朝向正确率 true 27.7%，empty 25.8%，random 25.6%；partner 20.2%，opposite 17.5%。闭环里换成 partner 指令后，到被指令目标的进度从 +13.2% 变成 −3.0%；换成 opposite 后为 −95.8%；四种条件的朝向正确率都在 0–21%，没有朝被指令目标收敛。模型的主要行为是固定转向偏置，文本改变的是动作分布，不是目标方向。

## 协议

同一批 AirSim 专家回放帧、同一段历史动作、同一个 checkpoint，只替换指令：

| 条件 | 指令来源 | 参考目标 |
|---|---|---|
| true | 本 episode | 本 episode 目标 |
| partner | 同起点 ≤1 m、目标最远 ≥10 m | 配对目标 |
| opposite | 同场景、目标方向与真实目标夹角 ≥120° | 那个目标 |
| random | 同场景随机另一 episode | 那个目标 |
| empty | 空字符串 | 本 episode 目标（仅转向参考） |

朝向正确率的分母是 |方位角| 在 15°–60° 的帧；预测 LEFT 且方位为负、或 RIGHT 且方位为正，记为 toward。

## 固定帧结果

| 模型 | true toward | partner | opposite | random | empty | true 的 LEFT/RIGHT |
|---|---:|---:|---:|---:|---:|---|
| V1 池化 | 0.277 | 0.202 | 0.175 | 0.256 | 0.258 | 0.098 / 0.407 |
| V2 辅助头 | 0.155 | 0.115 | 0.062 | 0.151 | 0.171 | 0.047 / 0.240 |
| V3 oracle 反事实 | 0.095 | 0.117 | 0.113 | 0.087 | 0.130 | 0.128 / 0.070 |
| V4 aligned oracle | 0.196 | 0.235 | 0.188 | 0.249 | 0.342 | 0.134 / 0.325 |
| V5 token | 0.147 | 0.117 | 0.075 | 0.175 | 0.043 | 0.058 / 0.211 |
| V6 微调文本 | 0.089 | 0.071 | 0.175 | 0.098 | 0.076 | 0.021 / 0.183 |

逐 episode 配对符号检验（相对 true 的 toward 率）：

- V1：partner −6.0 pp（p=0.45），opposite −16.6 pp（p=0.51），random −1.9 pp（p=1.0），empty −1.9 pp（p=0.14）。
- V2：opposite −11.0 pp（p=0.039），即相反目标反而更差；partner/random/empty 不显著。
- V3：empty +4.2 pp（p=0.035），说明“没有文本”略好于真实文本，不是目标条件化。
- V4：empty +14.0 pp（p=0.00016），同时 empty 下 RIGHT 占 66%，这是去掉文本后的右转偏置，不是读懂了空指令。
- V5：empty −11.2 pp（p=4.2e-7），文本存在显著改变行为；random 反而比 true 高 2.0 pp（p=0.70），partner/opposite 不优于 true。
- V6：opposite +19.1 pp（p=0.29，只有 9 条配对），不显著；其余接近零。

动作改变率相对 true：V1 7%–10%，V2 10%–11%，V3 18%–27%，V4 30%–39%，V5 18%–39%，V6 28%–49%。随机指令同样能造成 10%–35% 的改变，所以改变率只能说明文本敏感，不能说明目标条件化。

## 闭环路径检查

V5 token 模型在 5 条同时具备 partner 与 opposite 控制的 scene 3 episode 上，以 true/partner/opposite/empty 各跑 3 次，共 12 次。这个子集很小，SR 分辨率 20%，主要看轨迹是否朝被指令的目标偏移。

参考目标是**实际喂给模型的指令**对应的目标：true/empty 用本 episode 目标，partner 用配对目标，opposite 用那个相反目标。progress =（初始距离 − 最终距离）/ 初始距离。

| 条件 | 平均步数 | 初始距离 | 最终到被指令目标 | 最小距离 | progress | 朝向率 | 离开率 | 官方 SR（对真实目标） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| true | 66.9 | 47.1 m | 41.5 m | 37.1 m | +0.132 | 0.205 | 0.036 | 0.133 |
| partner | 63.6 | 48.0 m | 50.0 m | 44.1 m | −0.030 | 0.167 | 0.034 | 0.133 |
| opposite | 88.6 | 19.8 m | 34.0 m | 17.8 m | −0.958 | 0.214 | 0.162 | 0.267 |
| empty | 17.5 | 47.1 m | 51.6 m | 47.1 m | −0.097 | 0.000 | 0.000 | 0.000 |

- true 指令下平均只靠近 13%，最终仍在 41.5 m 外。
- partner 指令下到配对目标的进度是 −3.0%，轨迹没有朝被指令目标移动。
- opposite 子集的初始距离只有 19.8 m（部分 episode 起点就在相反目标附近），progress 分母小，−95.8% 不能与 true/partner 的约 48 m 直接比较；它的朝向率 0.214 也不高于 true，官方 SR 0.267 是 4/15 次，属于 5 条 episode 的噪声。
- empty 指令下模型平均 17.5 步就停止，完全不转向；文本存在是继续飞行的必要条件，但文本内容没有把方向指向目标。
- 闭环朝向率的分母是 15°–90° 方位帧，true 0.205、partner 0.167、opposite 0.214，三者接近，且离开率 0.034–0.162，没有出现“换个目标就朝新目标转”的模式。

## 复现

```bash
python3 -I tools/frame_counterfactual.py \
  --frames /root/rivermind-data/uav_rgb/airvln-smoke/frames_scene3 \
  --gt .../AerialVLN-S_val_seen.json --scene 3 \
  --ckpt .../ckpt/best.pt --out frame_cf_v1.json
```

V6 需要加 `--text-ft /root/rivermind-data/uav_rgb/airvln-smoke/text_goal_finetune30.pt`。V5 的 checkpoint 自带 `token_text=true`。

## 没做什么

- 没有把 opposite 限制在同一起点 ≤5 m；scene 3 里没有这样的配对，opposite 用的是同场景、目标方向 ≥120° 的另一条指令。
- 没有用人类改写或合成指令；所有指令来自 AerialVLN-S 本身。
- 没有把 closed-loop 条件扩到 29 条；同时满足 partner 与 opposite 的只有 5 条。
- 没有做词序、否定、地标替换等更细的文本对照。

## 下一步

- 固定帧结论已经足够否定“模型读懂了目的地”；闭环路径只用于确认轨迹层面没有隐藏效应。
- 若继续这条线，应先解决文本编码的目标判别力，而不是继续加动作级反事实监督。

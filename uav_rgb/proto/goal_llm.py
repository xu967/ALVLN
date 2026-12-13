"""X3-D 零样本选目标：本地 UAV-PUR-4B（Qwen3-VL-4B 微调，只用文本）读指令和目标表，分两层选。

  1. 类别层  场景里的物体类别（物体名去实例号，≤52 类）列成清单，把每个类别名整串的概率算出来
             （log P(名字各 token) + log P(<|im_end|>)，约束在清单内）。
  2. 实例层  首选类别若有多个实例，把这些实例连同各自 2.5 m 内最多 6 种其它物体（由目标表坐标算出）列成字母清单，
             读出各字母的概率。
  最终分数 = 类别 log 概率 + 1e-3 × 分类器 log 概率 + INSTANCE_WEIGHT × 实例 log 比值（相对均匀）。
整航线留出开发集 A 半上选的参数；B 半 top1 0.303 -> 0.435，SAGE 测试航线句 0.258 -> 0.468
（/root/rivermind-data/uav_rgb/tmp/locator-x3-20261208/x3d/REPORT_X3D.md）。
只读指令文本和目标表（物体名、坐标），不读真值位姿。每集起飞时调用一次，约 0.25 s；模型常驻约 8.3 GiB 显存。
"""
import math
import re
import time

import numpy as np
import torch

from proto.goal_phrase import split_instruction

MODEL_DIR = "/root/rivermind-fs/data/Drone-PUR/models/UAV-PUR-4B"
CLASSIFIER_WEIGHT = 1e-3       # 分类器只在 LLM 打平时起作用
INSTANCE_WEIGHT = 0.25         # A 半上选（0.1–1 之间 B 半 0.433–0.435，不敏感）
NEIGHBOR_M, NEIGHBOR_N = 2.5, 6
EVIDENCE_BATCH = 12            # 每个候选两条查询，仅离线对照用
LETTERS = [chr(ord("A") + i) for i in range(26)]
SYSTEM = ("An indoor drone receives one natural-language instruction and must fly to a single destination object "
          "in a pre-scanned room. The destination is where the drone should end up: if the instruction asks to "
          "bring, move, put or deliver something to X, the destination is X, not the item being carried or the "
          "place it is taken from.")
ASK_KIND = ("Which object type is the destination? Answer with the object type name exactly as written in the list, "
            "nothing else.")
ASK_INSTANCE = ("All candidates below are the same kind of object; which one is the destination? Use the nearby objects "
                "mentioned in the instruction. Answer with the letter only.")
ASK_MATCH = ("Does the neighborhood support this candidate as the destination? "
             "Use only landmarks describing the destination, ignoring the starting point and carried items. "
             "Answer Yes or No.")


def destination_phrase(instruction):
    """自由输入先找终点中心词，原句仍完整交给实例层。只处理单目的地请求。"""
    if not re.search(r"[\u4e00-\u9fff]", instruction):
        head, modifier, _ = split_instruction(instruction)
        return head, bool(modifier)
    phrase = re.split(r"前往|飞到|移到|送到|停在|去往|到达|去", instruction.strip())[-1]
    phrase = re.sub(r"[，,。！! ]*(?:并|然后)?(?:停下|悬停|停止|停住)?[。！! ]*$", "", phrase)
    phrase = re.sub(r"(?:前面|前方|附近|旁边|前|旁)$", "", phrase)
    parts = re.split(r"(?:旁边|旁|附近|左侧|右侧|左边|右边|对面|后面|前面|边上)的?", phrase)
    head = re.sub(r"^(?:那|这|一)(?:个|把|台|张|盏|扇|只|座|棵)", "", parts[-1])
    return head or phrase, len(parts) > 1


def kind(name):
    return re.sub(r"_\d+$", "", name).replace("_", " ")


def goal_kinds(goal):
    return {kind(o) for o in goal["objects"]}


def goal_label(goal):
    return " and ".join(sorted(goal_kinds(goal))[:3])


def neighbor_text(goals, i, n=NEIGHBOR_N, max_m=NEIGHBOR_M):
    """离目标 i 最近的 n 种其它物体（名字与它不同、不重复）及距离。"""
    xy = np.array([[g["x"], g["y"]] for g in goals])
    d = np.hypot(*(xy - xy[i]).T)
    own, used, out = goal_label(goals[i]), set(), []
    for j in np.argsort(d):
        lab = goal_label(goals[j])
        if j == i or lab == own or lab in used or d[j] > max_m:
            continue
        used.add(lab)
        out.append(f"{lab} {d[j]:.1f} m")
        if len(out) == n:
            break
    return ", ".join(out)


class GoalLLM:
    def __init__(self, model_dir=MODEL_DIR, device="cuda", *, manual=False):
        self.manual = manual
        from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration, logging
        logging.set_verbosity_error()
        start = time.time()
        self.device = torch.device(device)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(model_dir, dtype=torch.bfloat16,
                                                                     device_map=str(self.device)).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.end = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.letters = [self.tokenizer.encode(c, add_special_tokens=False)[0] for c in LETTERS]
        self.load_s = time.time() - start
        print(f"[goal_llm] {model_dir} 载入 {self.load_s:.1f} s", flush=True)

    def _chat(self, user):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
        text = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return self.tokenizer(text, return_tensors="pt", add_special_tokens=False).to(self.device)

    @torch.no_grad()
    def kind_log_prob(self, sentence, kinds, count):
        """类别层：[K] 各类别名整串的 log 概率（在清单内归一化）。"""
        from transformers import DynamicCache
        body = "\n".join(f"- {k} ({count[k]})" for k in kinds)
        enc = self._chat(f"Object types in the room (number of instances in brackets):\n{body}\n\n"
                         f"Instruction: \"{sentence.strip()}\"\n\n{ASK_KIND}")
        seqs = [self.tokenizer.encode(k, add_special_tokens=False) + [self.end] for k in kinds]
        width = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), width), self.end, dtype=torch.long, device=self.device)
        valid = torch.zeros(len(seqs), width, dtype=torch.bool, device=self.device)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s)
            valid[i, :len(s)] = True
        cache = DynamicCache(config=self.model.config.text_config)
        first = self.model(**enc, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[0, -1].float()
        cache.batch_repeat_interleave(len(seqs))            # 提示的 KV 复制 K 份，所有类别名一次批量前向
        rest = self.model(input_ids=ids, past_key_values=cache, use_cache=True).logits.float()
        logp = torch.log_softmax(torch.cat([first[None, None].expand(len(seqs), 1, -1), rest[:, :-1]], 1), -1)
        score = (logp.gather(2, ids[:, :, None])[..., 0] * valid).sum(1)
        return torch.log_softmax(score, 0)

    @torch.no_grad()
    def instance_log_ratio(self, sentence, goals, members, kind_name):
        """实例层：members（类别 kind_name 的目标编号，≥2 个）-> [len(members)] log 概率 + log(个数)。"""
        members = members[:len(LETTERS)]
        body = "\n".join(f"{LETTERS[i]}. {kind_name}; near: "
                         f"{neighbor_text(goals, j) or 'nothing within 2.5 m'}" for i, j in enumerate(members))
        enc = self._chat(f"Candidates:\n{body}\n\nInstruction: \"{sentence.strip()}\"\n\n{ASK_INSTANCE}")
        logits = self.model(**enc, logits_to_keep=1).logits[0, -1].float()
        return members, torch.log_softmax(logits[self.letters[:len(members)]], 0) + math.log(len(members))

    @torch.no_grad()
    def _match_log_odds(self, prompts):
        """每条提示独立比较 Yes 和 No。左侧补齐，最后一个 token 总是回答位置。"""
        answers = [self.tokenizer.encode(word, add_special_tokens=False) for word in ("Yes", "No")]
        if any(len(ids) != 1 for ids in answers):
            raise ValueError("当前分词器无法用单个 token 比较 Yes 和 No")
        yes, no = (ids[0] for ids in answers)
        messages = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
                    for prompt in prompts]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.tokenizer(text, padding=True, padding_side="left", return_tensors="pt",
                             add_special_tokens=False).to(self.device)
        logits = self.model(**enc, logits_to_keep=1).logits[:, -1].float()
        return logits[:, yes] - logits[:, no]

    def instance_evidence(self, sentence, goals, members, kind_name):
        """返回每个候选的两列分数。去掉参照物再问一次，量出模型对这处邻域本身的偏好。"""
        neutral = f"Fly to the {kind_name}."
        nearby = [neighbor_text(goals, i) or "nothing within 2.5 m" for i in members]
        prompts = [f'Candidate: {kind_name}; near: {context}\nInstruction: "{text}"\n{ASK_MATCH}'
                   for context in nearby for text in (sentence.strip(), neutral)]
        batches = [self._match_log_odds(prompts[i:i + EVIDENCE_BATCH])
                   for i in range(0, len(prompts), EVIDENCE_BATCH)]
        return torch.cat(batches).reshape(len(members), 2)

    def _manual_kind(self, sentence, kinds, count):
        head, has_relation = destination_phrase(sentence)
        if not head:
            raise ValueError("指令缺少目的地，未起飞")
        missing = "none of the above"
        query = f"Fly to the object named “{head}”. If it is missing, answer {missing}."
        scores = self.kind_log_prob(query, [*kinds, missing], {**count, missing: 1})
        index = int(scores.argmax())
        if index == len(kinds):
            raise ValueError(f"场地表未匹配到「{head}」，未起飞")
        if not has_relation and count[kinds[index]] > 1:
            raise ValueError(f"场地内有多处「{head}」，请补充相邻地标或相对位置，未起飞")
        return scores[:-1]

    def category_scores(self, sentence, goals, classifier_log_prob):
        """固定类别与分类器分数，供在线选点和离线实例对照共用。"""
        categories = [goal_kinds(g) for g in goals]
        kinds = sorted(set().union(*categories))
        count = {k: sum(k in names for names in categories) for k in kinds}
        predict_kind = self._manual_kind if self.manual else self.kind_log_prob
        kind_lp = predict_kind(sentence, kinds, count)
        member_of = torch.tensor([[k in names for k in kinds] for names in categories], device=self.device)
        per_goal = torch.where(member_of, kind_lp[None], -1e4).max(1).values
        score = per_goal + CLASSIFIER_WEIGHT * classifier_log_prob.float()
        top = kinds[int(kind_lp.argmax())]
        return score, top, [j for j, names in enumerate(categories) if top in names]

    def rank_instances(self, sentence, goals, prior, top, members):
        if len(members) < 2:
            return prior
        chosen, ratio = self.instance_log_ratio(sentence, goals, members, top)
        return add_instance_scores(prior, chosen, ratio)

    def scores(self, sentence, goals, classifier_log_prob):
        """[G] 最终分数。分类器传入同设备上的 log_softmax。"""
        prior, top, members = self.category_scores(sentence, goals, classifier_log_prob)
        return self.rank_instances(sentence, goals, prior, top, members)


def add_instance_scores(prior, members, log_ratio):
    score = prior.clone()
    score[members] += INSTANCE_WEIGHT * log_ratio
    return score

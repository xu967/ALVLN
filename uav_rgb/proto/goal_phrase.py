"""指令 -> (终点中心短语, 修饰短语, 起点短语) 的字符串规则，proto/locator.py 的文本匹配选目标用（X3-C，2026-12-08）。

零特权：只看指令文本和场地目标表里的物体名词。规则先找最后一个有效的去往介词（to/into/onto/toward；
「to」后面要跟限定词或场地物体名里的词，跳过不定式和 next to），找不到再看「放置动词 + 静态介词」，再看「走动动词」。
航线留出开发集 A 半上，终点中心短语与真目标物体名有词面重合的占 0.734（B 半 0.605）。
"""
import re

STOP = set("the a an your my this that some its their our his her of one".split())
DET = set("the a an your my one its their this that some our his her each any another these those".split())
PLACE_VERBS = ("put|place|store|set|leave|drop|hang|keep|organize|secure|deliver|move|bring|take|carry|transfer|relocate|return|"
               "arrange|position|stash|tuck|lay|rest|deposit|display|stack|load|toss|throw|slide|insert|pack")
STATIC_PREP = r"(?:inside|into|onto|in|on|at|by|near|beside|next to|close to|under|beneath|over|above|behind|against|within|among)"
GO_VERBS = r"(?:go|head|walk|fly|move|proceed|navigate|approach|visit|find|reach|check|inspect|travel|return|come|turn|look at|stop at)"
NOT_TO_BEFORE = {"next", "close", "due", "up", "according", "similar", "attached", "adjacent", "opposite", "closer", "nearer"}
VAGUE = r"(?:area|place|spot|section|side|zone|corner|region|part|location|space|room|setup|station|nook|end)"
REL = re.compile(r"\b(?:near|beside|next to|close to|by|under|beneath|over|above|below|behind|opposite|across from|in front of|"
                 r"in|on|at|with|that|which|where|along|between|facing|inside|within|among|from|so|for|and|to|"
                 r"located|positioned|placed|found|situated|lining|mounted|sitting|standing|hanging|kept|stored|set|"
                 r"just|right|directly|full|filled|holding|containing)\b")
WORD = re.compile(r"[a-z]+")


def norm_word(w):
    w = w.lower()
    for suf, rep in (("ies", "y"), ("ves", "f"), ("ches", "ch"), ("shes", "sh"), ("ses", "s"), ("s", "")):
        if len(w) > 3 and w.endswith(suf) and not w.endswith("ss"):
            return w[: -len(suf)] + rep
    return w


def words(s):
    return [norm_word(w) for w in WORD.findall(s.lower()) if w not in STOP]


def _strip_det(p):
    p = p.strip()
    p = re.sub(r"^(?:one of (?:the |those |these )?|any of the |some of the |each of the )", "", p)
    while True:
        q = re.sub(r"^(?:the|a|an|your|my|some|its|their|this|that|our|his|her|these|those)\s+", "", p)
        if q == p:
            return p
        p = q


def _head_mod(phrase):
    phrase = _strip_det(phrase)
    vague = re.match(rf"^(?:[a-z]+\s+)?{VAGUE}\b\s*(.*)$", phrase)
    if vague and vague.group(1):
        rest = re.sub(r"^(?:where|with|that has|that holds|that contains|near|by|beside|next to|of|containing|holding|for)\s+",
                      "", vague.group(1))
        rest = re.sub(r"^(?:the|a|an)\s+", "", rest)
        rest = re.sub(r"^(?:[a-z]+\s+)?(?:is|are)\s+(?:kept|placed|located|stored|positioned)\s+", "", rest)
        if rest:
            phrase = _strip_det(rest)
    parts = REL.split(phrase, maxsplit=1)
    head = parts[0].strip() or phrase
    mod = _strip_det(parts[1]) if len(parts) > 1 else ""
    return head, mod


def split_instruction(text, vocab=frozenset()):
    """-> (终点中心短语, 修饰短语, 起点短语)。vocab：场地物体名里出现的词（已 norm_word），用来认「to + 名词」。"""
    t = " " + text.lower().replace("’", "'").replace("-", " ") + " "
    t = re.sub(r"[;—–!?:]", ".", t)
    start = ""
    m = re.search(r"\bfrom (?:the |a |an |your |my |its )?([a-z' ]+?)(?= to | and | in | on | at | toward| towards| into| onto| over|[.,]|$)", t)
    if m:
        start = m.group(1).strip()
    cut = None
    # 1) 去往介词：to / into / onto / toward(s)，取最后一个有效的
    for m in re.finditer(r"\b(?:into|onto|towards|toward|to)\b", t):
        prev = (WORD.findall(t[:m.start()]) or [""])[-1]
        nxt = (WORD.findall(t[m.end():]) or [""])[0]
        follows_to = nxt in DET or norm_word(nxt) in vocab or nxt in ("where", "wherever")
        if m.group(0) == "to" and (prev in NOT_TO_BEFORE or not follows_to):
            continue
        cut = m.end()
    # 2) 放置动词 + 静态介词（put it in the cabinet）
    if cut is None:
        m = re.search(rf"\b(?:{PLACE_VERBS})\b[^.,]*?\b{STATIC_PREP}\b", t)
        if m and not re.search(r"\bfrom\b", m.group(0)[-12:]):
            cut = m.end()
    # 3) 走动动词 + 可选介词（go to / head toward / approach the X）
    if cut is None:
        m = re.search(rf"\b{GO_VERBS}\b(?:\s+(?:over|up|down|back|straight|directly))?(?:\s+(?:to|towards|toward|into|by|at|near|around|over to))?\s", t)
        if m:
            cut = m.end()
    if cut is None:
        return _strip_det(t.strip(" .")), "", start
    phrase = re.split(r"[.,]", t[cut:])[0]
    head, mod = _head_mod(phrase)
    return head, mod, start

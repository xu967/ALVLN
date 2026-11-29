#!/usr/bin/env python3
"""Studio 增量读取辅助：metrics.jsonl 事件流（tail_events）与训练文本日志（tail_text）。"""
import json
import os

EVENT_LIMIT = 200
TAIL_WINDOW = 1 << 20  # 首次/重载时只读末尾 1 MiB，避免长跑日志把 UI 卡住
HEAD_LEN = 64          # 首部指纹，识别同 inode 的原地重写
TAIL_TEXT_BYTES = 64 << 10


def _reset_tail(state, inode=None, head=None):
    state.clear()
    state.update(inode=inode, offset=0, partial=b"", head=head)


def tail_events(run_dir, state, limit=EVENT_LIMIT, window=TAIL_WINDOW):
    """读 metrics.jsonl 自上次调用后新增的完整行；返回 (events, reset)。

    state 由调用方持有并跨刷新复用。文件被截断/替换时 reset=True，调用方
    应清空旧日志。首次/重载只读末尾 window 字节、返回最后 limit 条；
    window=None / limit=None 表示读全量、不截断（Studio 的 Best Val 需要全部 val 事件）。
    shortcut: 用首 64 字节指纹识别同 inode 的原地重写；若新文件
    前 64 字节与旧文件相同，仍会按旧偏移读，需改成全文件 hash。
    """
    path = os.path.join(run_dir, "metrics.jsonl")
    try:
        st = os.stat(path)
    except OSError:
        _reset_tail(state)
        return [], True      # 文件没了就让调用方清空，别把旧事件当成当前

    reset = False
    if state.get("inode") != st.st_ino or st.st_size < state.get("offset", 0):
        _reset_tail(state, st.st_ino)
        reset = True

    try:
        with open(path, "rb") as f:
            head = f.read(HEAD_LEN)
            old_head = state.get("head")
            if old_head is None:
                state["head"] = head
            elif head[:len(old_head)] != old_head:
                # 同 inode 的原地重写（常写回更大文件）不触发上面的 size 检查；
                # 首部指纹变了就从头重读，避免从旧偏移切进新文件中间。
                _reset_tail(state, st.st_ino, head)
                reset = True
            else:
                # 文件不足 64 字节时追加会让指纹变长；前缀相同就是追加。
                state["head"] = head
            if reset and window is not None and st.st_size > window:
                f.seek(st.st_size - window)
                f.readline()  # 丢弃窗口首行的半截内容
            else:
                f.seek(state.get("offset", 0))
            chunk = f.read()
            state["offset"] = f.tell()
    except OSError:
        _reset_tail(state)
        return [], reset

    lines = (state.get("partial", b"") + chunk).split(b"\n")
    state["partial"] = lines.pop()  # 末尾无换行的半行留到下次
    events = []
    for raw in lines:
        line = raw.decode("utf-8", "replace").strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if isinstance(event, dict):
            events.append(event)
    if limit is None:
        return events, reset
    return (events[-limit:] if limit > 0 else []), reset


def load_events(run_dir, limit=EVENT_LIMIT):
    """一次性读取；GUI 用 tail_events 增量读。"""
    events, _ = tail_events(run_dir, {}, limit)
    return events


def tail_text(path, state, max_bytes=TAIL_TEXT_BYTES):
    """增量读文本文件；返回 (text, reset)。日志轮转/截断时 reset=True。

    只返回完整行：末尾没换行的半行留在 state["partial"]，下次追加后拼起来再显示。
    按 b"\\n" 切不会切坏 UTF-8（换行字节不会出现在多字节序列中间）。

    shortcut: 每次只读 max_bytes（64 KiB），日志产出快过它时显示会落后；
    接真实 trainer 后若看到追不上末尾，再改成循环读到 EOF。
    """
    try:
        st = os.stat(path)
    except OSError:
        state.clear()
        return "", False
    reset = False
    if state.get("inode") != st.st_ino or st.st_size < state.get("offset", 0):
        state.clear()
        state.update(inode=st.st_ino, offset=0, partial=b"")
        reset = True
    try:
        with open(path, "rb") as f:
            f.seek(state.get("offset", 0))
            chunk = f.read(max_bytes)
            state["offset"] = f.tell()
    except OSError:
        state.clear()
        return "", reset
    data = state.get("partial", b"") + chunk
    cut = data.rfind(b"\n")
    if cut < 0:
        if len(data) > max_bytes:
            # 单行超过一个窗口：再等下去内存无上限，先按当前内容显示（病态输入）。
            state["partial"] = b""
            return data.decode("utf-8", "replace"), reset
        state["partial"] = data
        return "", reset
    state["partial"] = data[cut + 1:]
    return data[:cut + 1].decode("utf-8", "replace"), reset

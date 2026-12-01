"""华容道核心模块。

六处修复与设计要点：

1. 落位按连续扫掠（``klt_slide_sweep``）：不再只比对帧末落点，而是沿拖动
   路径按固定子步长连续采样，任何子步发生碰撞即停，最后收敛到路径上最远的
   合法整格落点。快速甩动跨越多个格位时，中间格位被占用会被正确挡住，不会
   出现“越过空格/棋子”的瞬移。
2. 占用按格位掩码（``klt_occ_mask``）：棋盘占用表示为整数位掩码，碰撞判断
   基于棋子矩形实际覆盖到的格位，斜置拖动时边角压到相邻棋子同样判碰撞，
   取代轴对齐包围盒（AABB）像素重叠的判断方式。
3. 撤销按不可变快照（``klt_undo_snapshot``）：入栈的是只含基础类型的元组
   快照，不持有任何棋子对象引用；异步切关卡、对象池替换实例都不会影响历史
   快照，恢复时按快照重建全新实例。
4. 输入按单调时钟排序（``klt_input_clock``）：多点触控事件以单调时间戳为主
   键、到达序号为稳定次键排序，后到的事件不会覆盖先发生的滑动方向。
5. 步数按固定步长累计（``klt_move_fixed``）：仿真只在固定逻辑步长上推进，
   步数按一次操作实际跨过的整格数累计，与渲染帧率（60Hz/144Hz）完全无关。
6. 回放按操作日志重演（``klt_log_replay`` / ``replay_klotski``）：每次提交
   的移动写成不可变操作日志，从初始快照逐条重演即可确定性复现整局过程。
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

EPS = 1e-9
SUBSTEPS = 4  # 连续扫掠时每个格位的采样次数（1/4 格精度）
DEFAULT_WIDTH = 4
DEFAULT_HEIGHT = 5

# 经典“横刀立马”布局，4 列 5 行，坐标 (x, y) 为棋子左上角格位。
CLASSIC_LAYOUT: Dict[str, Any] = {
    "width": DEFAULT_WIDTH,
    "height": DEFAULT_HEIGHT,
    "goal": {"id": "cc", "x": 1, "y": 3},
    "pieces": [
        {"id": "cc", "x": 1, "y": 0, "w": 2, "h": 2},     # 曹操 2x2
        {"id": "zhang", "x": 0, "y": 0, "w": 1, "h": 2},  # 张飞
        {"id": "zhao", "x": 3, "y": 0, "w": 1, "h": 2},   # 赵云
        {"id": "ma", "x": 0, "y": 2, "w": 1, "h": 2},     # 马超
        {"id": "huang", "x": 3, "y": 2, "w": 1, "h": 2},  # 黄忠
        {"id": "guan", "x": 1, "y": 2, "w": 2, "h": 1},   # 关羽 2x1
        {"id": "s1", "x": 1, "y": 3, "w": 1, "h": 1},     # 卒
        {"id": "s2", "x": 2, "y": 3, "w": 1, "h": 1},
        {"id": "s3", "x": 0, "y": 4, "w": 1, "h": 1},
        {"id": "s4", "x": 3, "y": 4, "w": 1, "h": 1},
    ],
}

_EMPTY_SNAPSHOT: Tuple = ()


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------

def _floor_idx(value: float) -> int:
    return int(math.floor(value))


def _ceil_idx(value: float) -> int:
    # 恰好落在整数边界上时归到该格，避免 -1e-16 之类浮点误差多吞一格。
    return int(math.ceil(value - EPS))


def _rect_cells(x: float, y: float, w: int, h: int) -> List[Tuple[int, int]]:
    """矩形 (x, y, w, h) 实际覆盖到的全部格位（含浮点拖动时的压角格位）。"""
    xs = range(_floor_idx(x), _ceil_idx(x + w))
    ys = range(_floor_idx(y), _ceil_idx(y + h))
    return [(cx, cy) for cy in ys for cx in xs]


def _iter_pieces(pieces: Any) -> Iterable[Dict[str, Any]]:
    """兼容棋子字典 {id: piece}、棋子列表以及非法/空输入。"""
    if isinstance(pieces, dict):
        if "pieces" in pieces:  # 传入的是完整 state
            pieces = pieces["pieces"]
        else:
            return pieces.values()
    if isinstance(pieces, (list, tuple)):
        return pieces
    return ()


def _is_state(obj: Any) -> bool:
    return isinstance(obj, dict) and "pieces" in obj and "width" in obj


# ---------------------------------------------------------------------------
# 修复 2：占用按格位掩码
# ---------------------------------------------------------------------------

def klt_occ_mask(pieces: Any = None,
                 width: int = DEFAULT_WIDTH,
                 height: int = DEFAULT_HEIGHT,
                 ignore: Optional[str] = None) -> int:
    """计算棋盘占用位掩码，第 ``y * width + x`` 位为 1 表示该格位被占用。

    每个棋子按其完整 w×h 足迹（浮点位置下为矩形覆盖到的全部格位）置位；
    ``ignore`` 用于排除正在移动的棋子自身。返回纯整数，与棋子对象生命周期
    完全解耦，对象池换实例不会让掩码失效。
    """
    mask = 0
    for piece in _iter_pieces(pieces):
        if not isinstance(piece, dict):
            continue
        if ignore is not None and piece.get("id") == ignore:
            continue
        x, y = piece.get("x", 0), piece.get("y", 0)
        w, h = piece.get("w", 1), piece.get("h", 1)
        for cx, cy in _rect_cells(x, y, w, h):
            if 0 <= cx < width and 0 <= cy < height:
                mask |= 1 << (cy * width + cx)
    return mask


def _position_legal(x: float, y: float, w: int, h: int,
                    width: int, height: int, occ: int) -> bool:
    """格位掩码碰撞：越界或任一覆盖格位已被占用即非法（压角也算碰撞）。"""
    for cx, cy in _rect_cells(x, y, w, h):
        if not (0 <= cx < width and 0 <= cy < height):
            return False
        if occ & (1 << (cy * width + cx)):
            return False
    return True


# ---------------------------------------------------------------------------
# 修复 1：落位按连续扫掠
# ---------------------------------------------------------------------------

def _neutral_sweep(piece_id: Any, reason: str) -> Dict[str, Any]:
    return {
        "ok": False, "reason": reason, "id": piece_id,
        "x": None, "y": None, "dx": 0, "dy": 0,
        "distance": 0, "blocked": True,
    }


def _segment_clear(x0: float, y0: float, ix: int, iy: int,
                   piece: Dict[str, Any], width: int, height: int,
                   occ: int) -> bool:
    """沿 (0,0)→(ix,iy) 的完整路径做连续子步扫掠，任一点碰撞即失败。"""
    w, h = piece["w"], piece["h"]
    length = math.hypot(ix, iy)
    steps = max(1, int(math.ceil(length * SUBSTEPS)))
    for k in range(1, steps + 1):
        t = k / steps
        x, y = x0 + ix * t, y0 + iy * t
        if not _position_legal(x, y, w, h, width, height, occ):
            return False
    return True


def klt_slide_sweep(state: Any = None,
                    piece_id: Optional[str] = None,
                    dx: float = 0.0,
                    dy: float = 0.0) -> Dict[str, Any]:
    """连续扫掠落位。

    :param state: ``build_klotski`` 产生的棋盘状态
    :param piece_id: 被拖动棋子 id
    :param dx, dy: 本次拖动的格位位移，允许绝对值大于 1（快速甩动）或为
        小数（斜置拖动）
    :return: 结果字典：``x/y`` 为收敛后的整格落点，``dx/dy`` 为实际整格
        位移，``distance`` 为跨过的格位数，``blocked`` 表示途中是否遇到
        阻挡，``ok`` 表示请求本身是否被接受。

    流程：先把请求位移按完整跨过的格位数收敛为整格范围，再从请求的最远
    点向原点逐级枚举整格候选；每个候选都对起点→候选的完整路径做 1/4 格
    精度连续扫掠并以格位掩码校验完整足迹，第一个通过的候选即最远合法落点。
    这样快速甩动跨多格时中间障碍必被挡住，斜拖压角也必判碰撞，且结论不
    依赖采样点是否恰好落在整数边界上。
    """
    if not _is_state(state):
        return _neutral_sweep(piece_id, "bad-state")
    pieces = state["pieces"]
    if piece_id not in pieces:
        return _neutral_sweep(piece_id, "unknown-piece")

    piece = pieces[piece_id]
    x0, y0 = piece["x"], piece["y"]
    width, height = state["width"], state["height"]
    occ = klt_occ_mask(pieces, width, height, ignore=piece_id)

    dx = float(dx or 0.0)
    dy = float(dy or 0.0)
    if math.hypot(dx, dy) <= EPS:
        return {
            "ok": True, "reason": "zero", "id": piece_id,
            "x": x0, "y": y0, "dx": 0, "dy": 0,
            "distance": 0, "blocked": False,
        }

    sx = 1 if dx > 0 else -1
    sy = 1 if dy > 0 else -1
    max_ix = int(math.floor(abs(dx) + EPS))
    max_iy = int(math.floor(abs(dy) + EPS))

    rx = ry = 0
    blocked = False
    # 按离请求点的曼哈顿距离从远到近枚举候选，先命中即最远合法落点。
    for budget in range(max_ix + max_iy, 0, -1):
        found = False
        lo = max(0, budget - max_iy)
        hi = min(budget, max_ix)
        for ix_a in range(lo, hi + 1):
            iy_a = budget - ix_a
            ix, iy = sx * ix_a, sy * iy_a
            if _segment_clear(x0, y0, ix, iy, piece,
                              width, height, occ):
                rx, ry, found = ix, iy, True
                break
        if found:
            break
        blocked = True

    distance = abs(rx) + abs(ry)
    return {
        "ok": True,
        "reason": "blocked" if blocked else "ok",
        "id": piece_id,
        "x": x0 + rx,
        "y": y0 + ry,
        "dx": rx,
        "dy": ry,
        "distance": distance,
        "blocked": blocked,
    }


# ---------------------------------------------------------------------------
# 修复 3：撤销按不可变快照
# ---------------------------------------------------------------------------

def klt_undo_snapshot(state: Any = None) -> Tuple:
    """生成不可变棋盘快照（纯值元组，不引用任何棋子对象）。"""
    if not _is_state(state):
        return _EMPTY_SNAPSHOT
    goal = state.get("goal") or {}
    piece_tuple = tuple(sorted(
        (pid, p["x"], p["y"], p["w"], p["h"])
        for pid, p in state["pieces"].items()
    ))
    return (
        state["width"],
        state["height"],
        state.get("moves", 0),
        state.get("clock", 0.0),
        (goal.get("id"), goal.get("x"), goal.get("y")),
        piece_tuple,
    )


def _restore_snapshot(state: Dict[str, Any], snapshot: Sequence[Any]) -> None:
    """按快照重建全新棋子实例，与对象池中的旧实例无任何共享引用。"""
    if not snapshot:
        return
    width, height, moves, clock, goal_tuple, piece_tuple = snapshot
    state["width"] = width
    state["height"] = height
    state["moves"] = moves
    state["clock"] = clock
    state["goal"] = {"id": goal_tuple[0], "x": goal_tuple[1], "y": goal_tuple[2]}
    state["pieces"] = {
        pid: {"id": pid, "x": x, "y": y, "w": w, "h": h}
        for pid, x, y, w, h in piece_tuple
    }


def undo_klotski(state: Any = None) -> Dict[str, Any]:
    """弹出栈顶不可变快照并恢复一步；空栈时安全返回。"""
    if not _is_state(state):
        return {"ok": False, "reason": "bad-state", "restored": False}
    stack = state.setdefault("undo", [])
    if not stack:
        return {"ok": True, "reason": "empty-stack", "restored": False}
    snapshot = stack.pop()
    _restore_snapshot(state, snapshot)
    # 撤销本身不写操作日志，保证重演只由正式提交的移动构成。
    return {"ok": True, "reason": "undone", "restored": True,
            "snapshot": snapshot}


# ---------------------------------------------------------------------------
# 修复 4：输入按单调时钟排序
# ---------------------------------------------------------------------------

def klt_input_clock(events: Any = None) -> List[Dict[str, Any]]:
    """按单调时钟排序输入事件。

    排序键为 ``(t, seq)``：单调时间戳为主，同刻事件按到达序号稳定排列。
    多点触控同时上报两次滑动时，处理顺序只取决于事件实际发生时刻，后入队
    者不会覆盖先发生者的方向。返回新列表，不修改入参。
    """
    if not isinstance(events, (list, tuple)):
        return []
    ordered = [
        e for e in events
        if isinstance(e, dict)
    ]
    ordered.sort(key=lambda e: (e.get("t", 0.0), e.get("seq", 0)))
    return ordered


# ---------------------------------------------------------------------------
# 布局加载与状态构建
# ---------------------------------------------------------------------------

def load_klotski(spec: Any = None) -> Dict[str, Any]:
    """加载并规范化关卡布局。

    支持：``None``/无法识别的值 → 经典横刀立马；字符串 ``"classic"`` 同上；
    布局 dict（pieces 可为列表或 id 字典）；纯棋子列表（默认 4x5 棋盘）。
    """
    if spec is None or isinstance(spec, (int, float)):
        layout = CLASSIC_LAYOUT
    elif isinstance(spec, str):
        layout = CLASSIC_LAYOUT  # 当前仅内置经典关卡
    elif isinstance(spec, dict):
        layout = spec
    elif isinstance(spec, (list, tuple)):
        layout = {"pieces": list(spec)}
    else:
        layout = CLASSIC_LAYOUT

    width = layout.get("width", DEFAULT_WIDTH)
    height = layout.get("height", DEFAULT_HEIGHT)
    goal = layout.get("goal") or {"id": "cc", "x": 1, "y": 3}

    raw_pieces = layout.get("pieces", CLASSIC_LAYOUT["pieces"])
    if isinstance(raw_pieces, dict):
        raw_pieces = list(raw_pieces.values())
    pieces = []
    for p in raw_pieces:
        pieces.append({
            "id": p["id"],
            "x": int(p["x"]),
            "y": int(p["y"]),
            "w": int(p.get("w", 1)),
            "h": int(p.get("h", 1)),
        })
    return {"width": width, "height": height,
            "goal": dict(goal), "pieces": pieces}


def build_klotski(spec: Any = None) -> Dict[str, Any]:
    """构建完整游戏状态（棋子工作副本、撤销栈、操作日志、输入队列等）。"""
    layout = load_klotski(spec)
    pieces = {
        p["id"]: {"id": p["id"], "x": p["x"], "y": p["y"],
                  "w": p["w"], "h": p["h"]}
        for p in layout["pieces"]
    }
    state: Dict[str, Any] = {
        "width": layout["width"],
        "height": layout["height"],
        "goal": layout["goal"],
        "pieces": pieces,
        "undo": [],        # 不可变快照栈
        "log": [],         # 已提交操作日志（重演依据）
        "queue": [],       # 待处理输入事件
        "moves": 0,        # 固定步长累计步数
        "clock": 0.0,      # 单调逻辑时钟（秒）
        "seq": 0,          # 输入到达序号（同刻稳定排序）
    }
    state["base"] = klt_undo_snapshot(state)
    validation = validate_klotski(state)
    if not validation["ok"]:
        raise ValueError("invalid layout: %s" % validation["errors"])
    return state


# ---------------------------------------------------------------------------
# 修复 5：步数按固定步长累计
# ---------------------------------------------------------------------------

def klt_move_fixed(state: Any = None,
                   piece_id: Optional[str] = None,
                   dx: float = 0.0,
                   dy: float = 0.0,
                   seq: Optional[int] = None) -> Dict[str, Any]:
    """一次逻辑移动指令：连续扫掠落位 + 按实际跨格数累计步数。

    步数只在固定逻辑步上、按棋子实际跨过的整格数增加，与渲染帧数无关；
    同一操作序列在 60Hz 与 144Hz 下得到完全相同的步数。移动提交前压入
    不可变撤销快照，提交后追加操作日志。``seq`` 为输入事件的到达序号，
    缺省时由状态自动分配，保证日志序号唯一。
    """
    if not _is_state(state):
        return _neutral_sweep(piece_id, "bad-state")
    result = klt_slide_sweep(state, piece_id, dx, dy)
    if not result["ok"] or result["distance"] == 0:
        return result

    if seq is None:
        seq = state["seq"]
    state["seq"] = max(state["seq"], seq) + 1
    state["undo"].append(klt_undo_snapshot(state))
    piece = state["pieces"][piece_id]
    piece["x"] += result["dx"]
    piece["y"] += result["dy"]
    state["moves"] += result["distance"]
    state["log"].append({
        "t": state["clock"],
        "seq": seq,
        "piece": piece_id,
        "dx": result["dx"],
        "dy": result["dy"],
        "moves": result["distance"],
    })
    return result


def push_input_klotski(state: Dict[str, Any], event: Dict[str, Any]) -> Dict[str, Any]:
    """输入事件入队，缺失时间戳时盖单调逻辑时钟，序号自动分配。"""
    evt = dict(event)
    evt.setdefault("t", state["clock"])
    evt["seq"] = evt.get("seq", state["seq"])
    state["seq"] += 1
    state["queue"].append(evt)
    return evt


def _drain_due_inputs(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """取出所有到期事件，按 (t, seq) 单调时钟顺序处理。"""
    due = [e for e in state["queue"] if e.get("t", 0.0) <= state["clock"] + EPS]
    if not due:
        return []
    due_ids = {id(e) for e in due}
    state["queue"] = [e for e in state["queue"] if id(e) not in due_ids]
    processed = []
    for evt in klt_input_clock(due):
        if evt.get("type", "slide") != "slide":
            processed.append(evt)
            continue
        result = klt_move_fixed(
            state, evt.get("piece"),
            evt.get("dx", 0.0), evt.get("dy", 0.0),
            seq=evt["seq"],
        )
        evt["result"] = result
        processed.append(evt)
    return processed


def step_klotski(state: Any = None,
                 event: Optional[Dict[str, Any]] = None,
                 dt: float = 0.1) -> Dict[str, Any]:
    """推进一个固定逻辑步：时钟前进 ``dt``，入队新事件并处理所有到期输入。"""
    if not _is_state(state):
        return {"ok": False, "reason": "bad-state",
                "processed": 0, "queue": 0, "moves": 0}
    if event is not None:
        push_input_klotski(state, event)
    state["clock"] += float(dt)
    processed = _drain_due_inputs(state)
    return {
        "ok": True, "reason": "ok",
        "clock": state["clock"],
        "processed": len(processed),
        "queue": len(state["queue"]),
        "moves": state["moves"],
        "events": processed,
    }


# ---------------------------------------------------------------------------
# 校验 / 指标 / 审计 / 兜底
# ---------------------------------------------------------------------------

def validate_klotski(state: Any = None) -> Dict[str, Any]:
    """校验棋盘：所有棋子在界内且格位互不重叠，并给出是否达成目标。"""
    if not _is_state(state):
        return {"ok": False, "solved": False, "errors": ["bad-state"]}
    errors: List[str] = []
    occupied: Dict[int, str] = {}
    width, height = state["width"], state["height"]
    for pid, piece in state["pieces"].items():
        x, y, w, h = piece["x"], piece["y"], piece["w"], piece["h"]
        for cx, cy in _rect_cells(x, y, w, h):
            if not (0 <= cx < width and 0 <= cy < height):
                errors.append("piece %s out of bounds at (%d,%d)" % (pid, cx, cy))
                continue
            idx = cy * width + cx
            if idx in occupied:
                errors.append("cell (%d,%d) shared by %s and %s"
                              % (cx, cy, occupied[idx], pid))
            occupied[idx] = pid
    goal = state.get("goal") or {}
    target = state["pieces"].get(goal.get("id"))
    solved = bool(
        target is not None
        and target["x"] == goal.get("x")
        and target["y"] == goal.get("y")
    )
    return {"ok": not errors, "solved": solved, "errors": errors}


def metrics_klotski(state: Any = None) -> Dict[str, Any]:
    """汇总可排行指标：固定步长步数、棋子数、日志长度、撤销深度、是否通关。"""
    if not _is_state(state):
        return {"moves": 0, "pieces": 0, "log_ops": 0,
                "undo_depth": 0, "solved": False, "clock": 0.0}
    validation = validate_klotski(state)
    return {
        "moves": state["moves"],
        "pieces": len(state["pieces"]),
        "log_ops": len(state["log"]),
        "undo_depth": len(state["undo"]),
        "solved": validation["solved"],
        "clock": state["clock"],
    }


def audit_klotski(state: Any = None) -> Dict[str, Any]:
    """审计操作日志：时间戳单调、序号唯一、且重演结果与当前局面一致。"""
    if not _is_state(state):
        return {"ok": False, "ops": 0, "monotonic": False,
                "seq_unique": False, "replay_match": False, "errors": ["bad-state"]}
    log = state["log"]
    errors: List[str] = []
    monotonic = all(
        log[i]["t"] <= log[i + 1]["t"] + EPS
        for i in range(len(log) - 1)
    )
    if not monotonic:
        errors.append("log timestamps not monotonic")
    seqs = [op["seq"] for op in log]
    seq_unique = len(seqs) == len(set(seqs))
    if not seq_unique:
        errors.append("duplicate event sequence ids")

    replayed = klt_log_replay(state["base"], log)
    replay_match = klt_undo_snapshot(replayed)[5] == klt_undo_snapshot(state)[5]
    if not replay_match:
        errors.append("replay diverges from current state")
    return {
        "ok": not errors,
        "ops": len(log),
        "monotonic": monotonic,
        "seq_unique": seq_unique,
        "replay_match": replay_match,
        "errors": errors,
    }


def fallback_klotski(state: Any = None,
                     cause: Optional[str] = None) -> Dict[str, Any]:
    """非法操作/坏状态的安全兜底：恢复最近快照，绝不让局面停在非法分支。"""
    if not _is_state(state):
        return {"ok": False, "recovered": False,
                "reason": "bad-state", "cause": cause}
    if validate_klotski(state)["ok"]:
        return {"ok": True, "recovered": False,
                "reason": "state-valid", "cause": cause}
    if state["undo"]:
        snapshot = state["undo"][-1]
        _restore_snapshot(state, snapshot)
    else:
        _restore_snapshot(state, state.get("base", _EMPTY_SNAPSHOT))
    return {
        "ok": validate_klotski(state)["ok"],
        "recovered": True,
        "reason": "restored-snapshot",
        "cause": cause,
        "snapshot": klt_undo_snapshot(state),
    }


# ---------------------------------------------------------------------------
# 修复 6：回放按操作日志重演
# ---------------------------------------------------------------------------

def _state_from_base(base: Any) -> Dict[str, Any]:
    """从初始快照/布局/状态重建一份全新的游戏状态。"""
    if isinstance(base, dict) and "base" in base:
        base = base["base"]
    if isinstance(base, tuple) and base:
        width, height, _moves, _clock, goal_tuple, piece_tuple = base
        spec = {
            "width": width,
            "height": height,
            "goal": {"id": goal_tuple[0], "x": goal_tuple[1], "y": goal_tuple[2]},
            "pieces": [
                {"id": pid, "x": x, "y": y, "w": w, "h": h}
                for pid, x, y, w, h in piece_tuple
            ],
        }
    else:
        spec = base
    return build_klotski(spec)


def klt_log_replay(base: Any = None,
                   log: Optional[Sequence[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """从初始局面按操作日志逐条重演，返回确定性复现出来的新状态。

    重演走与正式提交相同的 ``klt_move_fixed`` 路径（扫掠 + 掩码校验 +
    固定步长计数），任何一条日志无法合法重演都会显式报错而不是静默偏航。
    """
    state = _state_from_base(base)
    for op in log or ():
        result = klt_move_fixed(
            state, op["piece"], op["dx"], op["dy"],
        )
        if not result["ok"] or result["distance"] != op.get(
                "moves", result["distance"]):
            raise ValueError("illegal op during replay: %r" % op)
    return state


def replay_klotski(state: Any = None,
                   log: Optional[Sequence[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """完整重演并与当前局面对账。"""
    if not _is_state(state):
        # 探测调用：以经典空日志安全重演。
        replayed = klt_log_replay(CLASSIC_LAYOUT, log or ())
        return {"ok": True, "match": True, "state": replayed,
                "snapshot": klt_undo_snapshot(replayed)}
    replayed = klt_log_replay(state, log if log is not None else state["log"])
    match = klt_undo_snapshot(replayed) == klt_undo_snapshot(state)
    return {
        "ok": match,
        "match": match,
        "state": replayed,
        "snapshot": klt_undo_snapshot(replayed),
    }


# ---------------------------------------------------------------------------
# 帧率无关的确定性验证
# ---------------------------------------------------------------------------

def _run_frame_loop(spec: Any, events: Sequence[Dict[str, Any]],
                    hz: float, fixed_dt: float = 0.1) -> Dict[str, Any]:
    """以指定渲染帧率跑同一输入脚本，仿真内部只按 fixed_dt 固定步长推进。"""
    state = build_klotski(spec)
    frame_dt = 1.0 / hz
    accumulator = 0.0
    wall = 0.0
    ordered = klt_input_clock(events)
    idx = 0
    deadline = (ordered[-1]["t"] if ordered else 0.0) + fixed_dt

    while wall < deadline + EPS:
        while idx < len(ordered) and ordered[idx]["t"] <= wall + EPS:
            push_input_klotski(state, ordered[idx])
            idx += 1
        accumulator += frame_dt
        while accumulator >= fixed_dt - EPS:
            accumulator -= fixed_dt
            state["clock"] += fixed_dt
            _drain_due_inputs(state)
        wall += frame_dt
    return state


def _determinism_key(state: Dict[str, Any]) -> Tuple:
    return (
        state["moves"],
        tuple(sorted(
            (pid, p["x"], p["y"]) for pid, p in state["pieces"].items()
        )),
        tuple(
            (op["piece"], op["dx"], op["dy"], op["moves"])
            for op in state["log"]
        ),
    )


def determinism_klotski(spec: Any = None,
                        events: Optional[Sequence[Dict[str, Any]]] = None,
                        hz: Sequence[float] = (60.0, 144.0),
                        fixed_dt: float = 0.1) -> Dict[str, Any]:
    """同一输入脚本在多个渲染帧率下运行，比较最终局面是否逐格一致。"""
    layout = load_klotski(spec)
    events = events or ()
    runs = []
    for rate in hz:
        final_state = _run_frame_loop(layout, events, rate, fixed_dt)
        runs.append({
            "hz": rate,
            "moves": final_state["moves"],
            "key": _determinism_key(final_state),
        })
    baseline = runs[0]["key"] if runs else None
    deterministic = bool(runs) and all(r["key"] == baseline for r in runs)
    return {
        "deterministic": deterministic,
        "hz": list(hz),
        "runs": [{"hz": r["hz"], "moves": r["moves"]} for r in runs],
    }

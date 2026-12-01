"""六个缺陷修复的针对性回归测试。

对应关系：
1. klt_slide_sweep —— 连续扫掠，甩动跨格被中间阻挡时不得瞬移
2. klt_occ_mask    —— 格位掩码，斜拖压角必须判碰撞（AABB 漏判场景）
3. klt_undo_snapshot —— 不可变快照，对象池换实例/事后改棋子不影响历史
4. klt_input_clock —— 单调时钟排序，同刻事件按 (t, seq) 处理
5. klt_move_fixed / determinism_klotski —— 固定步长，60Hz 与 144Hz 结果一致
6. klt_log_replay  —— 操作日志确定性重演
"""

import copy

import pytest

from game.klotski import (
    build_klotski,
    klt_slide_sweep,
    klt_occ_mask,
    klt_undo_snapshot,
    undo_klotski,
    klt_input_clock,
    klt_move_fixed,
    klt_log_replay,
    replay_klotski,
    validate_klotski,
    fallback_klotski,
    determinism_klotski,
    audit_klotski,
    metrics_klotski,
    _drain_due_inputs,
)


def _open_board():
    """4x4 空棋盘上放一个 1x1 棋子 A 于 (0,0)。"""
    return build_klotski({
        "width": 4,
        "height": 4,
        "goal": {"id": "a", "x": 0, "y": 3},
        "pieces": [{"id": "a", "x": 0, "y": 0, "w": 1, "h": 1}],
    })


def _board_with_wall():
    """4x4：A 在 (0,0)，墙 W 在 (2,0)，A 沿 +x 最多走到 (1,0)。"""
    return build_klotski({
        "width": 4,
        "height": 4,
        "goal": {"id": "a", "x": 0, "y": 3},
        "pieces": [
            {"id": "a", "x": 0, "y": 0, "w": 1, "h": 1},
            {"id": "w", "x": 2, "y": 0, "w": 1, "h": 1},
        ],
    })


# -- 1. 连续扫掠 -------------------------------------------------------------

def test_sweep_flick_across_open_cells_counts_all_cells():
    state = _open_board()
    res = klt_slide_sweep(state, "a", 3, 0)
    assert res["ok"] and res["x"] == 3 and res["y"] == 0
    assert res["dx"] == 3 and res["distance"] == 3  # 甩过 3 格按 3 格结算


def test_sweep_blocked_midway_does_not_teleport_over_piece():
    state = _board_with_wall()
    res = klt_slide_sweep(state, "a", 3, 0)
    # 旧逻辑只看帧末落点 (3,0) 会记成越过空格；扫掠必须停在墙前一格。
    assert res["x"] == 1 and res["y"] == 0
    assert res["distance"] == 1 and res["blocked"] is True


def test_sweep_diagonal_corner_pressure_is_collision():
    # A 在 (0,0)，斜拖到 (1,1)，该角格 Wd 被占，且两个轴向邻居 Wr/Wc
    # 也被占，任何非零整格候选都会在连续扫掠中压到相邻棋子。
    # 旧的 AABB 整数落点判断对同尺寸目标会漏判，格位掩码必须判碰撞并把
    # 整格位移回退为 (0,0)。
    state = build_klotski({
        "width": 3,
        "height": 3,
        "goal": {"id": "a", "x": 0, "y": 2},
        "pieces": [
            {"id": "a", "x": 0, "y": 0, "w": 1, "h": 1},
            {"id": "wr", "x": 1, "y": 0, "w": 1, "h": 1},
            {"id": "wc", "x": 0, "y": 1, "w": 1, "h": 1},
            {"id": "wd", "x": 1, "y": 1, "w": 1, "h": 1},
        ],
    })
    res = klt_slide_sweep(state, "a", 1, 1)
    assert res["dx"] == 0 and res["dy"] == 0
    assert res["x"] == 0 and res["y"] == 0 and res["blocked"] is True


def test_sweep_diagonal_fractional_path_detects_corner_pressure_early():
    # 轴向邻居空闲、但斜向角格被占：整格轴向移动仍合法，而浮点斜拖的
    # 中间位置（角压）必须被掩码碰撞挡住，不允许走到斜向整格。
    state = build_klotski({
        "width": 3,
        "height": 3,
        "goal": {"id": "a", "x": 0, "y": 2},
        "pieces": [
            {"id": "a", "x": 0, "y": 0, "w": 1, "h": 1},
            {"id": "wd", "x": 1, "y": 1, "w": 1, "h": 1},
        ],
    })
    res = klt_slide_sweep(state, "a", 1, 1)
    assert res["distance"] == 1  # 只允许走一个轴向整格，斜向整格被拒
    assert (res["dx"], res["dy"]) in ((1, 0), (0, 1))
    assert res["blocked"] is True


def test_sweep_fractional_drag_snaps_to_last_full_cell():
    state = _open_board()
    res = klt_slide_sweep(state, "a", 1.6, 0)
    assert res["x"] == 1 and res["distance"] == 1


# -- 2. 格位掩码 -------------------------------------------------------------

def test_occ_mask_marks_full_footprint():
    state = build_klotski()
    cc_mask = klt_occ_mask([state["pieces"]["cc"]], 4, 5)
    assert cc_mask == (
        (1 << (0 * 4 + 1)) | (1 << (0 * 4 + 2))
        | (1 << (1 * 4 + 1)) | (1 << (1 * 4 + 2))
    )


def test_occ_mask_fractional_rectangle_covers_pressed_corners():
    # 1x1 棋子浮点中心偏在 (0,0)/(1,0) 之间时，两个格位都应被标记。
    mask = klt_occ_mask([{"id": "a", "x": 0.4, "y": 0.0, "w": 1, "h": 1}], 4, 4)
    assert mask & (1 << 0) and mask & (1 << 1)


def test_occ_mask_ignore_self_and_no_object_reference():
    state = build_klotski()
    mask_with = klt_occ_mask(state["pieces"], 4, 5)
    mask_without = klt_occ_mask(state["pieces"], 4, 5, ignore="cc")
    assert mask_with & mask_without == mask_without
    # 事后替换对象池中的棋子实例，掩码（纯整数）依然有效。
    state["pieces"]["cc"] = {"id": "cc", "x": 1, "y": 0, "w": 2, "h": 2}
    assert isinstance(mask_with, int)


# -- 3. 不可变快照 -----------------------------------------------------------

def test_undo_snapshot_is_value_tuple_and_isolated_from_later_mutation():
    state = build_klotski()
    snap = klt_undo_snapshot(state)
    assert isinstance(snap, tuple)
    klt_move_fixed(state, "s1", 0, 1)
    # 历史快照不被后续移动影响。
    piece_map = {pid: (x, y) for pid, x, y, _w, _h in snap[5]}
    assert piece_map["s1"] == (1, 3)
    assert state["pieces"]["s1"]["y"] == 4


def test_undo_restores_after_object_pool_swap():
    state = build_klotski()
    klt_move_fixed(state, "s1", 0, 1)
    original = state["pieces"]["s1"]
    # 模拟异步切关卡时对象池把整个棋子实例换掉。
    state["pieces"] = {
        pid: {"id": p["id"], "x": 9, "y": 9, "w": p["w"], "h": p["h"]}
        for pid, p in state["pieces"].items()
    }
    assert state["pieces"]["s1"] is not original
    assert validate_klotski(state)["ok"] is False
    result = undo_klotski(state)
    assert result["restored"] is True
    assert state["pieces"]["s1"]["y"] == 3
    assert validate_klotski(state)["ok"] is True
    # 恢复出的是全新实例，不与被池化的旧对象共享。
    assert state["pieces"]["s1"] is not original


def test_undo_empty_stack_is_safe():
    state = build_klotski()
    assert undo_klotski(state)["restored"] is False


# -- 4. 单调时钟排序 ---------------------------------------------------------

def test_input_clock_orders_by_monotonic_time_then_sequence():
    events = [
        {"id": "later", "t": 0.5, "seq": 0, "piece": "a", "dx": 1},
        {"id": "first", "t": 0.1, "seq": 1, "piece": "a", "dy": 1},
        {"id": "tie-b", "t": 0.2, "seq": 5, "piece": "a", "dx": 1},
        {"id": "tie-a", "t": 0.2, "seq": 2, "piece": "a", "dy": -1},
    ]
    ordered = klt_input_clock(events)
    assert [e["id"] for e in ordered] == ["first", "tie-a", "tie-b", "later"]
    # 入参不被修改，多点触控同时上报也不会被到达顺序覆盖。
    assert events[0]["id"] == "later"


def test_two_simultaneous_swipes_resolve_by_clock_not_arrival():
    state = build_klotski({
        "width": 3,
        "height": 3,
        "goal": {"id": "a", "x": 2, "y": 2},
        "pieces": [{"id": "a", "x": 0, "y": 0, "w": 1, "h": 1}],
    })
    # 同一逻辑步到达：竖滑先发生(t 较小)，横滑后发生；
    # 即使横滑先入队，处理顺序也必须由单调时钟决定。
    state["queue"] = [
        {"type": "slide", "t": 0.11, "seq": 1, "piece": "a", "dx": 1, "dy": 0},
        {"type": "slide", "t": 0.10, "seq": 0, "piece": "a", "dx": 0, "dy": 1},
    ]
    state["clock"] = 0.2
    processed = _drain_due_inputs(state)
    assert processed[0]["dy"] == 1 and processed[1]["dx"] == 1
    assert (state["pieces"]["a"]["x"], state["pieces"]["a"]["y"]) == (1, 1)


# -- 5. 固定步长 -------------------------------------------------------------

def test_fixed_step_count_is_actual_cells_not_frames():
    state = _board_with_wall()
    res = klt_move_fixed(state, "a", 3, 0)  # 被挡住只走 1 格
    assert res["distance"] == 1 and state["moves"] == 1
    res = klt_move_fixed(state, "a", 0, 2)  # 再向下走 2 格
    assert state["moves"] == 3


def test_same_script_identical_at_60_and_144_hz():
    # 经典棋盘上四步合法移动，最终 s1 回 (1,3)、s2 在 (2,4)、s3 在 (1,4)。
    events = [
        {"type": "slide", "t": 0.05, "seq": 0, "piece": "s1", "dx": 0, "dy": 1},
        {"type": "slide", "t": 0.15, "seq": 1, "piece": "s2", "dx": 0, "dy": 1},
        {"type": "slide", "t": 0.25, "seq": 2, "piece": "s1", "dx": 0, "dy": -1},
        {"type": "slide", "t": 0.35, "seq": 3, "piece": "s3", "dx": 1, "dy": 0},
    ]
    report = determinism_klotski(None, events, hz=(60.0, 144.0))
    assert report["deterministic"] is True
    assert report["runs"][0]["moves"] == report["runs"][1]["moves"] == 4


# -- 6. 操作日志重演 ---------------------------------------------------------

def test_replay_reproduces_exact_state():
    state = build_klotski()
    klt_move_fixed(state, "s1", 0, 1)
    klt_move_fixed(state, "s2", 0, 1)
    klt_move_fixed(state, "s1", -1, 0)
    replayed = klt_log_replay(state["base"], state["log"])
    assert klt_undo_snapshot(replayed) == klt_undo_snapshot(state)
    report = replay_klotski(state)
    assert report["match"] is True
    # 重演出的是独立实例，改它不影响原局。
    replayed["pieces"]["s1"]["x"] = 7
    assert state["pieces"]["s1"]["x"] != 7


def test_audit_passes_for_clean_log():
    state = build_klotski()
    klt_move_fixed(state, "s1", 0, 1)
    klt_move_fixed(state, "s2", 0, 1)
    audit = audit_klotski(state)
    assert audit["ok"] and audit["monotonic"] and audit["seq_unique"]
    assert audit["replay_match"] and audit["ops"] == 2


def test_fallback_recovers_from_corrupted_state():
    state = build_klotski()
    klt_move_fixed(state, "s1", 0, 1)
    # 把 s1 搬到 s3 头上 (0,4)，两个棋子重叠，局面进入非法分支。
    state["pieces"]["s1"]["x"] = 0
    state["pieces"]["s1"]["y"] = 4
    assert validate_klotski(state)["ok"] is False
    recovered = fallback_klotski(state, cause="corrupt")
    assert recovered["recovered"] is True and validate_klotski(state)["ok"] is True
    # 回滚到最近快照：整步移动（连同重叠篡改）一起被撤销。
    assert (state["pieces"]["s1"]["x"], state["pieces"]["s1"]["y"]) == (1, 3)
    assert state["moves"] == 0


def test_classic_layout_is_valid_and_metrics_stable():
    state = build_klotski()
    assert validate_klotski(state)["ok"] is True
    m = metrics_klotski(state)
    assert m["pieces"] == 10 and m["moves"] == 0 and m["solved"] is False
    # 指标本身是纯值快照，不受对象池影响。
    snapshot_before = copy.deepcopy(m)
    state["pieces"] = {pid: dict(p) for pid, p in state["pieces"].items()}
    assert snapshot_before == m

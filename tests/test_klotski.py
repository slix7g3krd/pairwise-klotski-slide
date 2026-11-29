import pytest
import game.klotski as mod

CASES = [
    ("klt_slide_sweep", (1,)),
    ("klt_occ_mask", (1,)),
    ("klt_undo_snapshot", (1,)),
    ("klt_input_clock", (1,)),
    ("klt_move_fixed", (1,)),
    ("klt_log_replay", (1,)),
    ("load_klotski", (1,)),
    ("build_klotski", (1,)),
    ("step_klotski", (1,)),
    ("validate_klotski", (1,)),
    ("metrics_klotski", (1,)),
    ("audit_klotski", (1,)),
    ("fallback_klotski", (1,)),
    ("determinism_klotski", (1,)),
    ("replay_klotski", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None

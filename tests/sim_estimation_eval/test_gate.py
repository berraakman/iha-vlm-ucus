import math

from uavlm.interfaces import (
    CommandGate,
    CommandMode,
    ControlCommand,
    ControlSequence,
    Header,
    PlatformLimits,
    VehicleState,
)
from uavlm.runtime import DeadlineCommandGate


def _state(alt: float = 100.0, va: float = 25.0) -> VehicleState:
    return VehicleState(
        Header("VS-1", "M23", 10.0),
        10.0,
        10.0,
        (0.0, 0.0, -alt),
        (va, 0.0, 0.0),
        (0.0, 0.05, 0.0),
        va,
    )


def _seq(
    status: str = "ok",
    valid_until: float = 10.5,
    roll: float = 0.1,
    throttle: float = 0.3,
) -> ControlSequence:
    return ControlSequence(
        Header("CQ-1", "M14", 10.0),
        "ref-1",
        10.0,
        0.1,
        (ControlCommand(roll, 0.05, throttle),) * 5,
        status,
        0.01,
        valid_until,
    )


def test_nominal(platform: PlatformLimits) -> None:
    g = DeadlineCommandGate(platform)
    assert isinstance(g, CommandGate)
    c = g.authorize(_seq(), _state(), 10.2)
    assert c.mode == CommandMode.NOMINAL
    assert c.source_seq_id == "CQ-1"
    assert c.header.source == "M22"
    assert set(c.header.parent_ids) == {"CQ-1", "VS-1"}


def test_fallback_cases(platform: PlatformLimits) -> None:
    g = DeadlineCommandGate(platform)
    cases: dict[str, tuple[ControlSequence | None, float]] = {
        "no control sequence": (None, 10.2),
        "solver_status=failed": (_seq(status="failed"), 10.2),
        "solver_status=timeout": (_seq(status="timeout"), 10.2),
        "expired": (_seq(valid_until=10.1), 10.2),
        "bank_limit": (_seq(roll=platform.bank_max_rad + 0.1), 10.2),
        "throttle_range": (_seq(throttle=1.4), 10.2),
    }
    for reason, (seq, now) in cases.items():
        c = g.authorize(seq, _state(), now)
        assert c.mode == CommandMode.FALLBACK, reason
        assert reason in c.reason
        assert 0 < c.command.roll_rad <= platform.bank_max_rad
        assert 0.0 <= c.command.throttle <= 1.0


def test_loiter_holds_entry_altitude(platform: PlatformLimits) -> None:
    g = DeadlineCommandGate(platform)
    low = g.authorize(None, _state(alt=100.0), 10.0)
    later = g.authorize(None, _state(alt=90.0), 11.0)
    assert later.command.pitch_rad > low.command.pitch_rad
    g.authorize(_seq(), _state(alt=90.0), 10.2)
    again = g.authorize(None, _state(alt=90.0), 12.0)
    assert math.isclose(again.command.pitch_rad, low.command.pitch_rad, abs_tol=1e-9)

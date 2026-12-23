"""DeadlineCommandGate: the ``CommandGate`` slot (M22 + M15), the single writer to the aircraft.

NOMINAL only if a sequence exists, ``solver_status == "ok"``, ``now <= valid_until`` and the
command respects the platform limits. Anything else -> FALLBACK: a constant-bank right-hand
loiter that holds the altitude at which the fallback started.
"""
from __future__ import annotations

import math
from typing import Optional

from uavlm.interfaces import (
    AuthorizedCommand,
    CommandMode,
    ControlCommand,
    ControlSequence,
    Header,
    PlatformLimits,
    VehicleState,
)

G = 9.81
SOURCE = "M22"


class DeadlineCommandGate:
    source = SOURCE

    def __init__(
        self,
        platform: PlatformLimits,
        *,
        loiter_radius_m: Optional[float] = None,
        trim_pitch_rad: float = 0.05,
        trim_throttle: float = 0.22,
        altitude_gain_rad_per_m: float = 0.01,
        speed_gain_per_mps: float = 0.03,
    ) -> None:
        self.p = platform
        r_min = platform.min_turn_radius_m(platform.v_cruise_mps)
        self.loiter_radius_m = max(loiter_radius_m or 0.0, 1.3 * r_min)
        self.trim_pitch = trim_pitch_rad
        self.trim_throttle = trim_throttle
        self.k_alt = altitude_gain_rad_per_m
        self.k_v = speed_gain_per_mps
        self._hold_alt: Optional[float] = None
        self._count = 0
        self.fallback_count = 0

    def authorize(self, sequence: Optional[ControlSequence], state: VehicleState, now: float) -> AuthorizedCommand:
        reason = self._reject_reason(sequence, now)
        parents = (state.header.msg_id,) + ((sequence.header.msg_id,) if sequence is not None else ())
        self._count += 1
        header = Header(msg_id=f"AC-{self._count:06d}", source=SOURCE, stamp=now, parent_ids=parents)
        seq_id = sequence.header.msg_id if sequence is not None else None
        if reason is None:
            assert sequence is not None
            self._hold_alt = None
            return AuthorizedCommand(header, sequence.command_at(now), CommandMode.NOMINAL, seq_id, "ok")
        self.fallback_count += 1
        return AuthorizedCommand(header, self._loiter(state), CommandMode.FALLBACK, seq_id, f"loiter: {reason}")

    # ------------------------------------------------------------------ internals
    def _reject_reason(self, seq: Optional[ControlSequence], now: float) -> Optional[str]:
        if seq is None:
            return "no control sequence"
        if seq.solver_status != "ok":
            return f"solver_status={seq.solver_status}"
        if now > seq.valid_until + 1e-9:
            return f"expired (now={now:.2f} > valid_until={seq.valid_until:.2f})"
        if not seq.commands:
            return "empty control sequence"
        c = seq.command_at(now)
        if not all(math.isfinite(v) for v in (c.roll_rad, c.pitch_rad, c.throttle)):
            return "non-finite command"
        if abs(c.roll_rad) > self.p.bank_max_rad + 1e-6:
            return f"bank_limit (|roll|={math.degrees(abs(c.roll_rad)):.1f} deg)"
        if not 0.0 <= c.throttle <= 1.0:
            return f"throttle_range ({c.throttle:.2f})"
        return None

    def _loiter(self, state: VehicleState) -> ControlCommand:
        if self._hold_alt is None:
            self._hold_alt = max(state.altitude_m, 50.0)
        v = max(state.airspeed_mps, self.p.v_min_mps)
        bank = min(math.atan(v * v / (G * self.loiter_radius_m)), 0.8 * self.p.bank_max_rad)
        gamma = max(-0.6 * self.p.descent_angle_max_rad,
                    min(0.6 * self.p.climb_angle_max_rad, self.k_alt * (self._hold_alt - state.altitude_m)))
        throttle = self.trim_throttle + self.k_v * (self.p.v_cruise_mps - state.airspeed_mps) + 0.8 * gamma
        return ControlCommand(roll_rad=bank, pitch_rad=self.trim_pitch + gamma,
                              throttle=max(0.0, min(1.0, throttle)))

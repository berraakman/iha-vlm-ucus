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
    WorldMap,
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

    def reset(self) -> None:
        self._hold_alt = None
        self._count = 0
        self.fallback_count = 0

    def authorize(
        self,
        sequence: Optional[ControlSequence],
        state: VehicleState,
        now: float,
        world: Optional[WorldMap] = None,
    ) -> AuthorizedCommand:
        reason = self._reject_reason(sequence, state, now)
        parents = (state.header.msg_id,) + ((sequence.header.msg_id,) if sequence is not None else ())
        self._count += 1
        header = Header(msg_id=f"AC-{self._count:06d}", source=SOURCE, stamp=now, parent_ids=parents)
        seq_id = sequence.header.msg_id if sequence is not None else None
        if reason is None:
            assert sequence is not None
            self._hold_alt = None
            return AuthorizedCommand(header, sequence.command_at(now), CommandMode.NOMINAL, seq_id, "ok")
        self.fallback_count += 1
        return AuthorizedCommand(header, self._loiter(state, world), CommandMode.FALLBACK, seq_id, f"loiter: {reason}")

    # ------------------------------------------------------------------ internals
    def _reject_reason(self, seq: Optional[ControlSequence], state: VehicleState, now: float) -> Optional[str]:
        if seq is None:
            return "no control sequence"
        if seq.solver_status != "ok":
            return f"solver_status={seq.solver_status}"
        if not (math.isfinite(seq.valid_until) and math.isfinite(seq.start_time) and math.isfinite(now)):
            return "non-finite deadline"
        if not (math.isfinite(seq.dt) and seq.dt > 0.0):
            return f"invalid_dt ({seq.dt})"
        if now > seq.valid_until + 1e-9:
            return f"expired (now={now:.2f} > valid_until={seq.valid_until:.2f})"
        if not seq.commands:
            return "empty control sequence"
        c = seq.command_at(now)
        if not all(math.isfinite(v) for v in (c.roll_rad, c.pitch_rad, c.throttle)):
            return "non-finite command"
        if abs(c.roll_rad) > self.p.bank_max_rad + 1e-6:
            return f"bank_limit (|roll|={math.degrees(abs(c.roll_rad)):.1f} deg)"
        pitch_margin = math.radians(6.0)
        pitch_max = self.trim_pitch + self.p.climb_angle_max_rad + pitch_margin
        pitch_min = self.trim_pitch - self.p.descent_angle_max_rad - pitch_margin
        if c.pitch_rad > pitch_max or c.pitch_rad < pitch_min:
            return f"pitch_limit (pitch={math.degrees(c.pitch_rad):.1f} deg)"
        if not 0.0 <= c.throttle <= 1.0:
            return f"throttle_range ({c.throttle:.2f})"
        if state.altitude_m < self.p.min_safe_altitude_m + 5.0 and c.pitch_rad < self.trim_pitch - 0.02:
            return f"altitude_floor_dive (alt={state.altitude_m:.1f} m)"
        return None

    def _loiter(self, state: VehicleState, world: Optional[WorldMap] = None) -> ControlCommand:
        if self._hold_alt is None:
            self._hold_alt = max(state.altitude_m, self.p.min_safe_altitude_m + 20.0)
        v = max(state.airspeed_mps, self.p.v_min_mps)
        bank_mag = min(math.atan(v * v / (G * self.loiter_radius_m)), 0.8 * self.p.bank_max_rad)
        turn_sign = 1.0  # default right-hand loiter
        if world is not None:
            psi = state.heading_rad
            # starboard vs port loiter circle center
            rc = (state.position_ned[0] - self.loiter_radius_m * math.sin(psi),
                  state.position_ned[1] + self.loiter_radius_m * math.cos(psi))
            lc = (state.position_ned[0] + self.loiter_radius_m * math.sin(psi),
                  state.position_ned[1] - self.loiter_radius_m * math.cos(psi))
            nfz = world.no_fly_objects()
            if nfz:
                r_clear = min(math.hypot(rc[0] - o.position_ned[0], rc[1] - o.position_ned[1]) - o.radius_m for o in nfz)
                l_clear = min(math.hypot(lc[0] - o.position_ned[0], lc[1] - o.position_ned[1]) - o.radius_m for o in nfz)
                if r_clear < self.loiter_radius_m + 20.0 and l_clear > r_clear + 10.0:
                    turn_sign = -1.0
        bank = turn_sign * bank_mag
        gamma = max(-0.6 * self.p.descent_angle_max_rad,
                    min(0.6 * self.p.climb_angle_max_rad, self.k_alt * (self._hold_alt - state.altitude_m)))
        turn_extra = 0.5 * (1.0 / max(math.cos(bank), 0.5) - 1.0)
        throttle = self.trim_throttle + self.k_v * (self.p.v_cruise_mps - state.airspeed_mps) + 2.0 * max(0.0, gamma) + 0.8 * min(0.0, gamma) + turn_extra
        return ControlCommand(roll_rad=bank, pitch_rad=self.trim_pitch + gamma,
                              throttle=max(0.0, min(1.0, throttle)))

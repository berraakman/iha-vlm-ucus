import math
from typing import Final

from uavlm.interfaces import (
    AuthorizedCommand,
    CommandMode,
    ControlCommand,
    ControlSequence,
    G,
    Header,
    PlatformLimits,
    VehicleState,
    WorldMap,
)

SOURCE: Final[str] = "M22"
_LOITER_RADIUS_FACTOR: Final[float] = 1.3
_DEADLINE_EPS_S: Final[float] = 1e-9
_BANK_TOL_RAD: Final[float] = 1e-6
_PITCH_MARGIN_RAD: Final[float] = math.radians(6.0)
_ALT_FLOOR_BUFFER_M: Final[float] = 5.0
_ALT_FLOOR_PITCH_TOL_RAD: Final[float] = 0.02
_HOLD_ALT_MARGIN_M: Final[float] = 20.0
_LOITER_BANK_FRAC: Final[float] = 0.8
_LOITER_GAMMA_FRAC: Final[float] = 0.6
_NFZ_TURN_MARGIN_M: Final[float] = 20.0
_NFZ_TURN_HYSTERESIS_M: Final[float] = 10.0
_MIN_COS_BANK: Final[float] = 0.5


class DeadlineCommandGate:
    source: Final[str] = SOURCE

    def __init__(
        self,
        platform: PlatformLimits,
        *,
        loiter_radius_m: float | None = None,
        trim_pitch_rad: float = 0.05,
        trim_throttle: float = 0.22,
        altitude_gain_rad_per_m: float = 0.01,
        speed_gain_per_mps: float = 0.03,
    ) -> None:
        self.p = platform
        r_min = platform.min_turn_radius_m(platform.v_cruise_mps)
        self.loiter_radius_m = max(loiter_radius_m or 0.0, _LOITER_RADIUS_FACTOR * r_min)
        self.trim_pitch = trim_pitch_rad
        self.trim_throttle = trim_throttle
        self.k_alt = altitude_gain_rad_per_m
        self.k_v = speed_gain_per_mps
        self._hold_alt: float | None = None
        self._count: int = 0
        self.fallback_count: int = 0

    def reset(self) -> None:
        self._hold_alt = None
        self._count = 0
        self.fallback_count = 0

    def authorize(
        self,
        sequence: ControlSequence | None,
        state: VehicleState,
        now: float,
        world: WorldMap | None = None,
    ) -> AuthorizedCommand:
        reason = (
            "no control sequence" if sequence is None else self._reject_reason(sequence, state, now)
        )
        parents = (
            (state.header.msg_id, sequence.header.msg_id)
            if sequence is not None
            else (state.header.msg_id,)
        )
        self._count += 1
        header = Header(
            msg_id=f"AC-{self._count:06d}",
            source=SOURCE,
            stamp=now,
            parent_ids=parents,
        )
        seq_id = sequence.header.msg_id if sequence is not None else None
        if sequence is not None and reason is None:
            self._hold_alt = None
            return AuthorizedCommand(
                header,
                sequence.command_at(now),
                CommandMode.NOMINAL,
                seq_id,
                "ok",
            )
        self.fallback_count += 1
        return AuthorizedCommand(
            header,
            self._loiter(state, world),
            CommandMode.FALLBACK,
            seq_id,
            f"loiter: {reason}",
        )

    def _reject_reason(
        self,
        seq: ControlSequence,
        state: VehicleState,
        now: float,
    ) -> str | None:
        meta_err = _validate_sequence_metadata(seq, now)
        if meta_err is not None:
            return meta_err
        return self._validate_command_limits(seq.command_at(now), state)

    def _validate_command_limits(
        self,
        cmd: ControlCommand,
        state: VehicleState,
    ) -> str | None:
        if not all(math.isfinite(v) for v in (cmd.roll_rad, cmd.pitch_rad, cmd.throttle)):
            return "non-finite command"
        if abs(cmd.roll_rad) > self.p.bank_max_rad + _BANK_TOL_RAD:
            return f"bank_limit (|roll|={math.degrees(abs(cmd.roll_rad)):.1f} deg)"
        pitch_max = self.trim_pitch + self.p.climb_angle_max_rad + _PITCH_MARGIN_RAD
        pitch_min = self.trim_pitch - self.p.descent_angle_max_rad - _PITCH_MARGIN_RAD
        if cmd.pitch_rad > pitch_max or cmd.pitch_rad < pitch_min:
            return f"pitch_limit (pitch={math.degrees(cmd.pitch_rad):.1f} deg)"
        if not 0.0 <= cmd.throttle <= 1.0:
            return f"throttle_range ({cmd.throttle:.2f})"
        if (
            state.altitude_m < self.p.min_safe_altitude_m + _ALT_FLOOR_BUFFER_M
            and cmd.pitch_rad < self.trim_pitch - _ALT_FLOOR_PITCH_TOL_RAD
        ):
            return f"altitude_floor_dive (alt={state.altitude_m:.1f} m)"
        return None

    def _choose_turn_sign(self, state: VehicleState, world: WorldMap | None) -> float:
        if world is None:
            return 1.0
        nfz = world.no_fly_objects()
        if not nfz:
            return 1.0
        psi = state.heading_rad
        rc_n = state.position_ned[0] - self.loiter_radius_m * math.sin(psi)
        rc_e = state.position_ned[1] + self.loiter_radius_m * math.cos(psi)
        lc_n = state.position_ned[0] + self.loiter_radius_m * math.sin(psi)
        lc_e = state.position_ned[1] - self.loiter_radius_m * math.cos(psi)
        r_clear = min(
            math.hypot(rc_n - o.position_ned[0], rc_e - o.position_ned[1]) - o.radius_m for o in nfz
        )
        l_clear = min(
            math.hypot(lc_n - o.position_ned[0], lc_e - o.position_ned[1]) - o.radius_m for o in nfz
        )
        if (
            r_clear < self.loiter_radius_m + _NFZ_TURN_MARGIN_M
            and l_clear > r_clear + _NFZ_TURN_HYSTERESIS_M
        ):
            return -1.0
        return 1.0

    def _loiter(self, state: VehicleState, world: WorldMap | None = None) -> ControlCommand:
        if self._hold_alt is None:
            self._hold_alt = max(state.altitude_m, self.p.min_safe_altitude_m + _HOLD_ALT_MARGIN_M)
        v = max(state.airspeed_mps, self.p.v_min_mps)
        bank_mag = min(
            math.atan(v * v / (G * self.loiter_radius_m)),
            _LOITER_BANK_FRAC * self.p.bank_max_rad,
        )
        bank = self._choose_turn_sign(state, world) * bank_mag
        gamma = max(
            -_LOITER_GAMMA_FRAC * self.p.descent_angle_max_rad,
            min(
                _LOITER_GAMMA_FRAC * self.p.climb_angle_max_rad,
                self.k_alt * (self._hold_alt - state.altitude_m),
            ),
        )
        turn_extra = 0.5 * (1.0 / max(math.cos(bank), _MIN_COS_BANK) - 1.0)
        throttle = (
            self.trim_throttle
            + self.k_v * (self.p.v_cruise_mps - state.airspeed_mps)
            + 2.0 * max(0.0, gamma)
            + 0.8 * min(0.0, gamma)
            + turn_extra
        )
        return ControlCommand(
            roll_rad=bank,
            pitch_rad=self.trim_pitch + gamma,
            throttle=max(0.0, min(1.0, throttle)),
        )


def _validate_sequence_metadata(seq: ControlSequence, now: float) -> str | None:
    if seq.solver_status != "ok":
        return f"solver_status={seq.solver_status}"
    if not (
        math.isfinite(seq.valid_until) and math.isfinite(seq.start_time) and math.isfinite(now)
    ):
        return "non-finite deadline"
    if not (math.isfinite(seq.dt) and seq.dt > 0.0):
        return f"invalid_dt ({seq.dt})"
    if now > seq.valid_until + _DEADLINE_EPS_S:
        return f"expired (now={now:.2f} > valid_until={seq.valid_until:.2f})"
    if not seq.commands:
        return "empty control sequence"
    return None

"""Module protocols (source of truth: docs/INTERFACES.md).

A real implementation only needs these methods with these signatures and must
keep the behavioural guarantees listed in docs/INTERFACES.md.
"""
from __future__ import annotations

from typing import Optional, Protocol, runtime_checkable

from uavlm.interfaces.messages import (
    AuthorizedCommand,
    CameraFrame,
    CandidateSet,
    ControlSequence,
    CoverageEvidence,
    EvaluationSet,
    GroundingResult,
    MissionCommand,
    PlatformLimits,
    Reference,
    Scenario,
    Selection,
    SemanticPlan,
    SensorFrame,
    SubGoal,
    VehicleState,
    WorldMap,
)

# --------------------------------------------------------------------- Dilara Cömert


@runtime_checkable
class Simulator(Protocol):
    """M00/M01 + 6DOF plant."""

    def reset(self, scenario: Scenario) -> SensorFrame: ...

    def step(self, command: AuthorizedCommand, dt: float) -> SensorFrame: ...

    def ground_truth(self) -> VehicleState:
        """EVALUATION ONLY. Never feed this to a policy module."""
        ...


@runtime_checkable
class StateEstimator(Protocol):
    """M02 (estimation) + M23: EKF state and wind."""

    def update(self, frame: SensorFrame, now: float) -> VehicleState: ...


@runtime_checkable
class CommandGate(Protocol):
    """M22 + M15: deadline check and single writer; fallback = loiter."""

    def authorize(
        self,
        sequence: Optional[ControlSequence],
        state: VehicleState,
        now: float,
        world: Optional[WorldMap] = None,
    ) -> AuthorizedCommand: ...


# --------------------------------------------------------------------- Berra Akman


@runtime_checkable
class CoverageProjector(Protocol):
    """M02 (visual): camera view projected onto the ground."""

    def project(self, camera: CameraFrame, state: VehicleState, world: WorldMap) -> CoverageEvidence: ...


@runtime_checkable
class SceneInterpreter(Protocol):
    """M03-M05: frozen Qwen 3.5 + structured CoT."""

    def interpret(
        self, mission: MissionCommand, camera: Optional[CameraFrame], state: VehicleState, world: WorldMap
    ) -> SemanticPlan: ...


@runtime_checkable
class ClaimGrounder(Protocol):
    """M06: five-state claim grounding."""

    def ground(
        self,
        plan: SemanticPlan,
        state: VehicleState,
        coverage: Optional[CoverageEvidence],
        world: WorldMap,
        now: float,
    ) -> GroundingResult: ...


# --------------------------------------------------------------------- Recep Kaan Karaman


@runtime_checkable
class CandidateGenerator(Protocol):
    """M09 (+M07/M08): 3D Dubins, kinodynamic search, optimisation."""

    def generate(
        self,
        state: VehicleState,
        goal: SubGoal,
        platform: PlatformLimits,
        world: Optional[WorldMap] = None,
    ) -> CandidateSet: ...


@runtime_checkable
class CandidateEvaluator(Protocol):
    """M10: feasibility + risk, energy, observation quality, tracking effort."""

    def evaluate(
        self,
        candidates: CandidateSet,
        state: VehicleState,
        goal: SubGoal,
        grounding: GroundingResult,
        platform: PlatformLimits,
        world: Optional[WorldMap] = None,
    ) -> EvaluationSet: ...


@runtime_checkable
class Selector(Protocol):
    """M11: rule-based -> learned risk evaluator + CVaR-PPO."""

    def select(
        self,
        candidates: CandidateSet,
        evaluations: EvaluationSet,
        grounding: GroundingResult,
        state: VehicleState,
        goal: Optional[SubGoal] = None,
        platform: Optional[PlatformLimits] = None,
        world: Optional[WorldMap] = None,
    ) -> Selection: ...


@runtime_checkable
class ReferenceSupervisor(Protocol):
    """M12 + M13: bounded refinement, then full-horizon feasibility re-check."""

    def refine_and_check(
        self,
        selection: Selection,
        candidates: CandidateSet,
        state: VehicleState,
        platform: PlatformLimits,
        world: Optional[WorldMap] = None,
    ) -> Reference: ...


@runtime_checkable
class Controller(Protocol):
    """M14: NMPC."""

    def solve(self, reference: Reference, state: VehicleState, platform: PlatformLimits, now: float) -> ControlSequence: ...

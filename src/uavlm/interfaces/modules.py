from typing import Protocol, runtime_checkable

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


@runtime_checkable
class Simulator(Protocol):
    def reset(self, scenario: Scenario) -> SensorFrame: ...

    def step(self, command: AuthorizedCommand, dt: float) -> SensorFrame: ...

    def ground_truth(self) -> VehicleState: ...


@runtime_checkable
class StateEstimator(Protocol):
    def update(self, frame: SensorFrame, now: float) -> VehicleState: ...


@runtime_checkable
class CommandGate(Protocol):
    def authorize(
        self,
        sequence: ControlSequence | None,
        state: VehicleState,
        now: float,
        world: WorldMap | None = None,
    ) -> AuthorizedCommand: ...


@runtime_checkable
class CoverageProjector(Protocol):
    def project(
        self,
        camera: CameraFrame,
        state: VehicleState,
        world: WorldMap,
    ) -> CoverageEvidence: ...


@runtime_checkable
class SceneInterpreter(Protocol):
    def interpret(
        self,
        mission: MissionCommand,
        camera: CameraFrame | None,
        state: VehicleState,
        world: WorldMap,
    ) -> SemanticPlan: ...


@runtime_checkable
class ClaimGrounder(Protocol):
    def ground(
        self,
        plan: SemanticPlan,
        state: VehicleState,
        coverage: CoverageEvidence | None,
        world: WorldMap,
        now: float,
    ) -> GroundingResult: ...


@runtime_checkable
class CandidateGenerator(Protocol):
    def generate(
        self,
        state: VehicleState,
        goal: SubGoal,
        platform: PlatformLimits,
        world: WorldMap | None = None,
    ) -> CandidateSet: ...


@runtime_checkable
class CandidateEvaluator(Protocol):
    def evaluate(
        self,
        candidates: CandidateSet,
        state: VehicleState,
        goal: SubGoal,
        grounding: GroundingResult,
        platform: PlatformLimits,
        world: WorldMap | None = None,
    ) -> EvaluationSet: ...


@runtime_checkable
class Selector(Protocol):
    def select(
        self,
        candidates: CandidateSet,
        evaluations: EvaluationSet,
        grounding: GroundingResult,
        state: VehicleState,
        goal: SubGoal | None = None,
        platform: PlatformLimits | None = None,
        world: WorldMap | None = None,
    ) -> Selection: ...


@runtime_checkable
class ReferenceSupervisor(Protocol):
    def refine_and_check(
        self,
        selection: Selection,
        candidates: CandidateSet,
        state: VehicleState,
        platform: PlatformLimits,
        world: WorldMap | None = None,
    ) -> Reference: ...


@runtime_checkable
class Controller(Protocol):
    def solve(
        self,
        reference: Reference,
        state: VehicleState,
        platform: PlatformLimits,
        now: float,
    ) -> ControlSequence: ...

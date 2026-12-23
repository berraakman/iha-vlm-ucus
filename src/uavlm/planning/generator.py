import itertools
from typing import Final, Protocol

from uavlm.interfaces import (
    CandidateSet,
    Header,
    PlatformLimits,
    SubGoal,
    Trajectory,
    VehicleState,
    WorldMap,
)
from uavlm.planning.dubins3d import Dubins3DGenerator
from uavlm.planning.evaluator import FeasibilityRiskEvaluator
from uavlm.planning.kinodynamic import KinodynamicSearchGenerator
from uavlm.planning.optimizer import CasadiTrajectoryOptimizer


class _TrajectorySubGenerator(Protocol):
    def reset(self) -> None: ...

    def generate_trajectories(
        self,
        state: VehicleState,
        goal: SubGoal,
        platform: PlatformLimits,
        world: WorldMap | None = None,
        *,
        prefix: str = ...,
    ) -> list[Trajectory]: ...


class CompositeCandidateGenerator:
    source: Final[str] = "M09"

    def __init__(
        self,
        *,
        dubins: Dubins3DGenerator | None = None,
        kinodynamic: KinodynamicSearchGenerator | None = None,
        optimizer: CasadiTrajectoryOptimizer | None = None,
        flow_generator: _TrajectorySubGenerator | None = None,
        enable_kinodynamic: bool = True,
        enable_optimizer: bool = True,
        enable_flow_matching: bool = False,
    ) -> None:
        self.dubins = dubins or Dubins3DGenerator()
        self.kinodynamic = kinodynamic or KinodynamicSearchGenerator()
        self.optimizer = optimizer or CasadiTrajectoryOptimizer()
        self.flow_generator = flow_generator
        self.enable_kinodynamic = enable_kinodynamic
        self.enable_optimizer = enable_optimizer
        self.enable_flow_matching = enable_flow_matching and flow_generator is not None
        self._quick_check = FeasibilityRiskEvaluator()
        self._ids = itertools.count(1)

    def reset(self) -> None:
        self._ids = itertools.count(1)
        self.dubins.reset()
        self.kinodynamic.reset()
        self.optimizer.reset()
        if self.flow_generator is not None:
            self.flow_generator.reset()
        self._quick_check.reset()

    def generate(
        self,
        state: VehicleState,
        goal: SubGoal,
        platform: PlatformLimits,
        world: WorldMap | None = None,
    ) -> CandidateSet:
        seq = next(self._ids)
        cands: list[Trajectory] = []

        cands.extend(
            self.dubins.generate_trajectories(
                state, goal, platform, world, prefix=f"d3d-{goal.goal_id}-{seq}"
            )
        )

        if self.enable_kinodynamic:
            cands.extend(
                self.kinodynamic.generate_trajectories(
                    state, goal, platform, world, prefix=f"ha-{goal.goal_id}-{seq}"
                )
            )

        if self.enable_flow_matching and self.flow_generator is not None:
            cands.extend(
                self.flow_generator.generate_trajectories(
                    state, goal, platform, world, prefix=f"fm-{goal.goal_id}-{seq}"
                )
            )

        if self.enable_optimizer and cands:
            feasible_seeds = [
                c
                for c in cands
                if self._quick_check.check_trajectory(c, state, platform, world) is None
            ]
            seed = (
                min(feasible_seeds, key=lambda t: t.times[-1] - t.times[0])
                if feasible_seeds
                else cands[0]
            )
            opt_traj = self.optimizer.optimize_seed(
                seed, state, goal, platform, world, traj_id=f"opt-{goal.goal_id}-{seq}"
            )
            if opt_traj is not None:
                cands.append(opt_traj)

        return CandidateSet(
            header=Header(
                msg_id=f"CS-{seq:06d}",
                source=self.source,
                stamp=state.time,
                parent_ids=(state.header.msg_id,),
            ),
            goal_id=goal.goal_id,
            candidates=tuple(cands),
        )

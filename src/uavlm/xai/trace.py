import json
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Self

ORDER: Final[tuple[str, ...]] = (
    "AuthorizedCommand",
    "ControlSequence",
    "Reference",
    "Selection",
    "EvaluationSet",
    "CandidateSet",
    "GroundingResult",
    "CoverageEvidence",
    "SemanticPlan",
    "VehicleState",
    "SensorFrame",
)


@dataclass(slots=True)
class DecisionTrace:
    nodes: dict[str, tuple[str, dict[str, Any]]] = field(default_factory=dict)
    frames: dict[str, str] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> Self:
        with Path(path).open(encoding="utf-8") as fh:
            return cls.from_records(json.loads(line) for line in fh if line.strip())

    @classmethod
    def from_records(cls, records: Iterable[dict[str, Any]]) -> Self:
        trace = cls()
        for record in records:
            msg = record["msg"]
            msg_id = (msg.get("header") or {}).get("msg_id")
            if msg_id is None:
                continue
            trace.nodes.setdefault(msg_id, (record["type"], msg))
            if record["type"] == "SensorFrame" and msg.get("camera"):
                trace.frames[msg["camera"]["frame_id"]] = msg_id
        return trace

    def parents(self, msg_id: str) -> list[str]:
        ids = self.nodes[msg_id][1]["header"].get("parent_ids", []) if msg_id in self.nodes else []
        out = [self.frames.get(p, p) for p in ids]
        return [p for p in dict.fromkeys(out) if p in self.nodes]

    def missing_parents(self, msg_id: str) -> list[str]:
        ids = self.nodes[msg_id][1]["header"].get("parent_ids", []) if msg_id in self.nodes else []
        return [p for p in ids if self.frames.get(p, p) not in self.nodes]

    def chain(self, msg_id: str) -> dict[str, list[str]]:
        found: dict[str, list[str]] = {}
        seen = {msg_id}
        queue = deque([msg_id])
        while queue:
            cur = queue.popleft()
            if cur not in self.nodes:
                continue
            found.setdefault(self.nodes[cur][0], []).append(cur)
            for parent in self.parents(cur):
                if parent not in seen:
                    seen.add(parent)
                    queue.append(parent)
        return found

    def nearest(self, msg_id: str, type_name: str) -> dict[str, Any] | None:
        ids = self.chain(msg_id).get(type_name)
        if ids is None or not ids:
            return None
        return self.nodes[ids[0]][1]

    def explain(self, command_id: str) -> list[str]:
        kind, cmd = self.nodes[command_id]
        if kind != "AuthorizedCommand":
            msg = f"{command_id} is a {kind}, not an AuthorizedCommand"
            raise ValueError(msg)
        lines = [f"Komut: {cmd['mode']} ({cmd['reason']})"]
        if (sel := self.nearest(command_id, "Selection")) is not None:
            lines.append(f"Rota: {sel['selected_traj_id']} ({sel['policy']}: {sel['reason']})")
        if (ev := self.nearest(command_id, "EvaluationSet")) is not None:
            rejected = [
                f"{e['traj_id']}: {e['first_violation']}"
                for e in ev["evaluations"]
                if not e["feasible"]
            ]
            if rejected:
                lines.append("Elenen rotalar: " + "; ".join(rejected))
        if (gr := self.nearest(command_id, "GroundingResult")) is not None:
            lines.extend(
                f"İddia {c['claim_id']}: {c['status']} ({c['reason']})" for c in gr["claims"]
            )
        if (plan := self.nearest(command_id, "SemanticPlan")) is not None:
            steps = " -> ".join(g["kind"] for g in plan["subgoals"]) or "adım yok"
            lines.append(f"Plan {plan['header']['msg_id']}: {steps} ({plan['model_name']})")
        return lines

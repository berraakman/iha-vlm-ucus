"""Decision trace (M17): follow ``parent_ids`` in ``runs/<id>/trace.jsonl`` from a command back to the camera frame."""
from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

ORDER = ("AuthorizedCommand", "ControlSequence", "Reference", "Selection", "EvaluationSet", "CandidateSet",
         "GroundingResult", "CoverageEvidence", "SemanticPlan", "VehicleState", "SensorFrame")


@dataclass
class DecisionTrace:
    nodes: dict[str, tuple[str, dict[str, Any]]] = field(default_factory=dict)  # msg_id -> (type, message)
    frames: dict[str, str] = field(default_factory=dict)  # camera frame id -> msg_id of the SensorFrame that carried it

    @classmethod
    def load(cls, path: str | Path) -> "DecisionTrace":
        with Path(path).open(encoding="utf-8") as fh:
            return cls.from_records(json.loads(line) for line in fh if line.strip())

    @classmethod
    def from_records(cls, records: Iterable[dict[str, Any]]) -> "DecisionTrace":
        t = cls()
        for r in records:
            msg = r["msg"]
            msg_id = (msg.get("header") or {}).get("msg_id")
            if msg_id is None:
                continue  # Scenario, PlatformLimits, SubGoal
            t.nodes.setdefault(msg_id, (r["type"], msg))  # a plan repeated by the call profile counts once
            if r["type"] == "SensorFrame" and msg.get("camera"):
                t.frames[msg["camera"]["frame_id"]] = msg_id
        return t

    def parents(self, msg_id: str) -> list[str]:
        """Known parents; a camera frame id stands for the SensorFrame that carried it."""
        ids = self.nodes[msg_id][1]["header"].get("parent_ids", []) if msg_id in self.nodes else []
        out = [self.frames.get(p, p) for p in ids]
        return [p for p in dict.fromkeys(out) if p in self.nodes]

    def missing_parents(self, msg_id: str) -> list[str]:
        ids = self.nodes[msg_id][1]["header"].get("parent_ids", []) if msg_id in self.nodes else []
        return [p for p in ids if self.frames.get(p, p) not in self.nodes]

    def chain(self, msg_id: str) -> dict[str, list[str]]:
        """Nearest ancestors by message type (the message itself included), breadth first."""
        found: dict[str, list[str]] = {}
        seen, queue = {msg_id}, deque([msg_id])
        while queue:
            cur = queue.popleft()
            if cur not in self.nodes:
                continue
            found.setdefault(self.nodes[cur][0], []).append(cur)
            for p in self.parents(cur):
                if p not in seen:
                    seen.add(p)
                    queue.append(p)
        return found

    def nearest(self, msg_id: str, type_name: str) -> Optional[dict[str, Any]]:
        ids = self.chain(msg_id).get(type_name)
        return self.nodes[ids[0]][1] if ids else None

    def explain(self, command_id: str) -> list[str]:
        """Why was this command sent? One short Turkish line per link that exists."""
        kind, cmd = self.nodes[command_id]
        if kind != "AuthorizedCommand":
            raise ValueError(f"{command_id} is a {kind}, not an AuthorizedCommand")
        lines = [f"Komut: {cmd['mode']} ({cmd['reason']})"]
        if (sel := self.nearest(command_id, "Selection")) is not None:
            lines.append(f"Rota: {sel['selected_traj_id']} ({sel['policy']}: {sel['reason']})")
        if (ev := self.nearest(command_id, "EvaluationSet")) is not None:
            out = [f"{e['traj_id']}: {e['first_violation']}" for e in ev["evaluations"] if not e["feasible"]]
            if out:
                lines.append("Elenen rotalar: " + "; ".join(out))
        if (gr := self.nearest(command_id, "GroundingResult")) is not None:
            lines += [f"İddia {c['claim_id']}: {c['status']} ({c['reason']})" for c in gr["claims"]]
        if (plan := self.nearest(command_id, "SemanticPlan")) is not None:
            steps = " -> ".join(g["kind"] for g in plan["subgoals"]) or "adım yok"
            lines.append(f"Plan {plan['header']['msg_id']}: {steps} ({plan['model_name']})")
        return lines

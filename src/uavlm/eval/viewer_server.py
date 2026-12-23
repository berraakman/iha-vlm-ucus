"""Local results viewer: serves runs/ and a small read-only web page on 127.0.0.1.

This is Dilara's evaluation tool (flights, metrics, experiment tables). It is separate from
Berra's mission UI in ui/, which will replay the same trace.jsonl files later.
The page never sends commands to an aircraft; the only action is starting a new simulated
run in this process ("Yeni uçuş"), with whitelisted scenario/method and range-checked numbers.
"""
from __future__ import annotations

import json
import mimetypes
import re
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional
from urllib.parse import unquote, urlparse

from uavlm.sim.config import REPO_ROOT

STATIC = Path(__file__).with_name("viewer").resolve()
SCENARIO_DIR = REPO_ROOT / "configs" / "scenarios"
_RUN_LOCK = threading.Lock()
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
# Fixed types: on Windows mimetypes reads the registry, which can map .js to text/plain and break the page.
_CTYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
           ".css": "text/css; charset=utf-8", ".json": "application/json; charset=utf-8",
           ".png": "image/png", ".jpg": "image/jpeg", ".svg": "image/svg+xml",
           ".jsonl": "text/plain; charset=utf-8", ".md": "text/plain; charset=utf-8", ".csv": "text/plain; charset=utf-8"}

# name -> (min, max) for the "Yeni uçuş" form
_RANGES: dict[str, tuple[float, float]] = {
    "wind_mps": (0, 20), "wind_from_deg": (0, 360), "gust_std_mps": (0, 5), "sensor_delay_s": (0, 1),
    "mass_scale": (0.5, 1.5), "drag_scale": (0.5, 1.5), "cloud_cover": (0, 1),
}


def _read_json(p: Path) -> Optional[dict[str, Any]]:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def build_index(runs_root: Path) -> dict[str, Any]:
    runs: list[dict[str, Any]] = []
    experiments: list[dict[str, Any]] = []
    if not runs_root.exists():
        return {"runs": runs, "experiments": experiments}
    for trace in sorted(runs_root.rglob("trace.jsonl")):
        d = trace.parent
        rid = d.relative_to(runs_root).as_posix()
        m = _read_json(d / "metrics.json") or {}
        tr = _read_json(d / "tracker.json") or {}
        runs.append({
            "id": rid,
            "experiment": rid.split("/runs/")[0] if "/runs/" in rid else None,
            "scenario_id": m.get("scenario_id") or tr.get("scenario_id"),
            "method": m.get("method") or tr.get("method"),
            "seed": m.get("seed"),
            "condition_id": m.get("condition_id"),
            "success": m.get("success"),
            "progress": m.get("progress"),
            "mission_time_s": m.get("mission_time_s"),
            "has_flight_png": (d / "flight.png").exists(),
            "has_tracker": (d / "tracker.json").exists(),
            "mtime": trace.stat().st_mtime,
        })
    for summ in sorted(runs_root.rglob("summary.csv")):
        d = summ.parent
        eid = d.relative_to(runs_root).as_posix()
        experiments.append({
            "id": eid,
            "plots": sorted(p.relative_to(runs_root).as_posix() for p in (d / "plots").glob("*.png"))
            if (d / "plots").exists() else [],
            "has_results": (d / "results.csv").exists(),
            "mtime": summ.stat().st_mtime,
        })
    runs.sort(key=lambda r: -r["mtime"])
    experiments.sort(key=lambda e: -e["mtime"])
    return {"runs": runs, "experiments": experiments}


def options() -> dict[str, Any]:
    from uavlm.eval.methods import available_methods, try_register_team_methods
    from uavlm.sim.config import load_scenario

    try_register_team_methods()
    scen = []
    for p in sorted(SCENARIO_DIR.glob("*.yaml")):
        try:
            sc = load_scenario(p)
            scen.append({"file": p.name, "scenario_id": sc.scenario_id, "text": sc.mission.text})
        except (KeyError, TypeError, ValueError):
            continue
    return {"scenarios": scen, "methods": available_methods(), "ranges": _RANGES}


def start_run(runs_root: Path, body: dict[str, Any]) -> dict[str, Any]:
    from uavlm.eval.methods import available_methods, try_register_team_methods
    from uavlm.eval.runner import run_single

    if not isinstance(body, dict):
        raise ValueError("request body must be a JSON object")
    try_register_team_methods()
    scen_file = str(body.get("scenario", ""))
    if not re.fullmatch(r"[A-Za-z0-9_\-]+\.yaml", scen_file) or not (SCENARIO_DIR / scen_file).exists():
        raise ValueError("unknown scenario")
    method = str(body.get("method", ""))
    if method not in available_methods():
        raise ValueError("unknown method")
    cond: dict[str, float] = {}
    for k, (lo, hi) in _RANGES.items():
        if body.get(k) not in (None, ""):
            v = float(body[k])
            if not (lo <= v <= hi):
                raise ValueError(f"{k} must be in [{lo}, {hi}]")
            cond[k] = v
    seed = int(body["seed"]) if body.get("seed") not in (None, "") else None
    if seed is not None and seed < 0:
        raise ValueError("seed must be >= 0")
    stem = scen_file[:-5]
    safe_method = re.sub(r"[^A-Za-z0-9_+-]", "-", method)
    with _RUN_LOCK:
        ts = f"{time.strftime('%Y%m%d-%H%M%S')}-{int((time.time() % 1.0) * 1000):03d}"
        run_id = f"ui__{stem}__{safe_method}__{ts}"
        target_dir = runs_root / run_id
        suffix = 1
        while target_dir.exists():
            run_id = f"ui__{stem}__{safe_method}__{ts}_{suffix}"
            target_dir = runs_root / run_id
            suffix += 1
        row = run_single(SCENARIO_DIR / scen_file, method, cond, seed, target_dir)
    return {"id": run_id, "success": row.get("success")}


def _is_loopback_host(host_header: Optional[str]) -> bool:
    if not host_header:
        return True
    parsed = urlparse(f"http://{host_header}")
    return (parsed.hostname or "").lower() in _LOOPBACK_HOSTS


def _is_same_origin(origin: Optional[str], host_header: Optional[str]) -> bool:
    if not origin:
        return True
    p = urlparse(origin)
    if p.scheme not in ("http", "https") or (p.hostname or "").lower() not in _LOOPBACK_HOSTS:
        return False
    if host_header:
        hp = urlparse(f"http://{host_header}")
        if p.port != hp.port:
            return False
    return True


def make_handler(runs_root: Path) -> type[BaseHTTPRequestHandler]:
    runs_root = runs_root.resolve()

    class Handler(BaseHTTPRequestHandler):
        server_version = "uavlm-viewer"

        def log_message(self, fmt: str, *args: Any) -> None:  # quiet console
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj: Any, code: int = 200) -> None:
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def _file(self, base: Path, rel: str) -> None:
            root = base.resolve()
            target = (root / rel).resolve()
            if root not in target.parents or not target.is_file():
                self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
                return
            ctype = _CTYPES.get(target.suffix.lower()) or mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            self._send(200, target.read_bytes(), ctype)

        def do_GET(self) -> None:  # noqa: N802
            if not _is_loopback_host(self.headers.get("Host")):
                self._send(HTTPStatus.FORBIDDEN, b"forbidden host", "text/plain")
                return
            path = unquote(urlparse(self.path).path)
            if path in ("/", "/index.html"):
                self._file(STATIC, "index.html")
            elif path.startswith("/static/"):
                self._file(STATIC, path[len("/static/"):])
            elif path == "/api/index.json":
                self._json(build_index(runs_root))
            elif path == "/api/options.json":
                self._json(options())
            elif path.startswith("/runs/"):
                self._file(runs_root, path[len("/runs/"):])
            else:
                self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")

        def do_POST(self) -> None:  # noqa: N802
            if not _is_loopback_host(self.headers.get("Host")):
                self._json({"error": "forbidden host"}, HTTPStatus.FORBIDDEN)
                return
            origin = self.headers.get("Origin")
            fetch_site = (self.headers.get("Sec-Fetch-Site") or "").lower()
            if (origin and not _is_same_origin(origin, self.headers.get("Host"))) or fetch_site == "cross-site":
                self._json({"error": "cross-origin POST rejected"}, HTTPStatus.FORBIDDEN)
                return
            if (origin or fetch_site) and "application/json" not in (self.headers.get("Content-Type") or "").lower():
                self._json({"error": "Content-Type must be application/json"}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
                return
            if urlparse(self.path).path != "/api/run":
                self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
                return
            try:
                raw_len = int(self.headers.get("Content-Length", "0"))
                if raw_len < 0 or raw_len > 10_000:
                    self._json({"error": "invalid Content-Length"}, 400)
                    return
                body = json.loads(self.rfile.read(raw_len) or b"{}")
                self._json(start_run(runs_root, body))
            except (ValueError, TypeError, KeyError) as exc:
                self._json({"error": str(exc)}, 400)
            except (OSError, RuntimeError) as exc:
                self._json({"error": str(exc)}, 500)

    return Handler


def serve(runs_root: Path = REPO_ROOT / "runs", port: int = 8765) -> ThreadingHTTPServer:
    runs_root.mkdir(parents=True, exist_ok=True)
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(runs_root))

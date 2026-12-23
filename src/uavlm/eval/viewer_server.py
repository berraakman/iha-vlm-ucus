import json
import mimetypes
import re
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, ClassVar, Final, override
from urllib.parse import unquote, urlparse

from uavlm.eval.methods import available_methods, try_register_team_methods
from uavlm.eval.runner import run_single
from uavlm.sim.config import REPO_ROOT, load_scenario

STATIC: Final[Path] = Path(__file__).with_name("viewer").resolve()
SCENARIO_DIR: Final[Path] = REPO_ROOT / "configs" / "scenarios"
_RUN_LOCK = threading.Lock()
_LOOPBACK_HOSTS: Final[frozenset[str]] = frozenset({"127.0.0.1", "localhost", "::1"})
_MAX_BODY_BYTES: Final[int] = 10_000
# Explicit map avoids Windows registry overrides mapping .js to text/plain
_CTYPES: Final[dict[str, str]] = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".svg": "image/svg+xml",
    ".jsonl": "text/plain; charset=utf-8",
    ".md": "text/plain; charset=utf-8",
    ".csv": "text/plain; charset=utf-8",
}
_RANGES: Final[dict[str, tuple[float, float]]] = {
    "wind_mps": (0.0, 20.0),
    "wind_from_deg": (0.0, 360.0),
    "gust_std_mps": (0.0, 5.0),
    "sensor_delay_s": (0.0, 1.0),
    "mass_scale": (0.5, 1.5),
    "drag_scale": (0.5, 1.5),
    "cloud_cover": (0.0, 1.0),
}


def _read_json(p: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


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
        runs.append(
            {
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
            }
        )
    for summ in sorted(runs_root.rglob("summary.csv")):
        d = summ.parent
        eid = d.relative_to(runs_root).as_posix()
        plots_dir = d / "plots"
        experiments.append(
            {
                "id": eid,
                "plots": (
                    sorted(p.relative_to(runs_root).as_posix() for p in plots_dir.glob("*.png"))
                    if plots_dir.exists()
                    else []
                ),
                "has_results": (d / "results.csv").exists(),
                "mtime": summ.stat().st_mtime,
            }
        )
    runs.sort(key=lambda r: -r["mtime"])
    experiments.sort(key=lambda e: -e["mtime"])
    return {"runs": runs, "experiments": experiments}


def options() -> dict[str, Any]:
    try_register_team_methods()
    scen: list[dict[str, str]] = []
    for p in sorted(SCENARIO_DIR.glob("*.yaml")):
        try:
            sc = load_scenario(p)
            scen.append({"file": p.name, "scenario_id": sc.scenario_id, "text": sc.mission.text})
        except (KeyError, TypeError, ValueError):
            continue
    return {"scenarios": scen, "methods": available_methods(), "ranges": _RANGES}


def start_run(runs_root: Path, body: object) -> dict[str, Any]:
    if not isinstance(body, dict):
        msg = "request body must be a JSON object"
        raise TypeError(msg)
    try_register_team_methods()
    scen_file = str(body.get("scenario", ""))
    if (
        not re.fullmatch(r"[A-Za-z0-9_\-]+\.yaml", scen_file)
        or not (SCENARIO_DIR / scen_file).exists()
    ):
        msg = "unknown scenario"
        raise ValueError(msg)
    method = str(body.get("method", ""))
    if method not in available_methods():
        msg = "unknown method"
        raise ValueError(msg)
    cond: dict[str, float] = {}
    for k, (lo, hi) in _RANGES.items():
        raw = body.get(k)
        if raw not in (None, ""):
            if isinstance(raw, bool) or not isinstance(raw, int | float | str):
                msg = f"{k} must be numeric"
                raise TypeError(msg)
            v = float(raw)
            if not (lo <= v <= hi):
                msg = f"{k} must be in [{lo}, {hi}]"
                raise ValueError(msg)
            cond[k] = v
    raw_seed = body.get("seed")
    if raw_seed in (None, ""):
        seed = None
    elif isinstance(raw_seed, int | str) and not isinstance(raw_seed, bool):
        seed = int(raw_seed)
    else:
        msg = "seed must be an integer"
        raise TypeError(msg)
    if seed is not None and seed < 0:
        msg = "seed must be >= 0"
        raise ValueError(msg)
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


def _is_loopback_host(host_header: str | None) -> bool:
    if host_header is None or not host_header:
        return True
    parsed = urlparse(f"http://{host_header}")
    return (parsed.hostname or "").lower() in _LOOPBACK_HOSTS


def _is_same_origin(origin: str | None, host_header: str | None) -> bool:
    if origin is None or not origin:
        return True
    p = urlparse(origin)
    if p.scheme not in ("http", "https") or (p.hostname or "").lower() not in _LOOPBACK_HOSTS:
        return False
    if host_header is not None and host_header:
        hp = urlparse(f"http://{host_header}")
        if p.port != hp.port:
            return False
    return True


class _ViewerHandler(BaseHTTPRequestHandler):
    server_version = "uavlm-viewer"
    runs_root: ClassVar[Path]

    @override
    def log_message(self, format: str, *args: object) -> None:
        del format, args

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj: object, code: int = HTTPStatus.OK) -> None:
        payload = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._send(code, payload, "application/json; charset=utf-8")

    def _file(self, base: Path, rel: str) -> None:
        root = base.resolve()
        target = (root / rel).resolve()
        if root not in target.parents or not target.is_file():
            self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
            return
        ctype = (
            _CTYPES.get(target.suffix.lower())
            or mimetypes.guess_type(target.name)[0]
            or "application/octet-stream"
        )
        self._send(HTTPStatus.OK, target.read_bytes(), ctype)

    def _check_post_headers(self) -> tuple[int, str] | None:
        host = self.headers.get("Host")
        if not _is_loopback_host(host):
            return (HTTPStatus.FORBIDDEN, "forbidden host")
        origin = self.headers.get("Origin")
        fetch_site = (self.headers.get("Sec-Fetch-Site") or "").lower()
        if (origin is not None and origin and not _is_same_origin(origin, host)) or (
            fetch_site == "cross-site"
        ):
            return (HTTPStatus.FORBIDDEN, "cross-origin POST rejected")
        has_browser_origin = (origin is not None and bool(origin)) or bool(fetch_site)
        content_type = (self.headers.get("Content-Type") or "").lower()
        if has_browser_origin and "application/json" not in content_type:
            return (HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Content-Type must be application/json")
        return None

    def do_GET(self) -> None:
        if not _is_loopback_host(self.headers.get("Host")):
            self._send(HTTPStatus.FORBIDDEN, b"forbidden host", "text/plain")
            return
        path = unquote(urlparse(self.path).path)
        if path in ("/", "/index.html"):
            self._file(STATIC, "index.html")
        elif path.startswith("/static/"):
            self._file(STATIC, path.removeprefix("/static/"))
        elif path == "/api/index.json":
            self._json(build_index(self.runs_root))
        elif path == "/api/options.json":
            self._json(options())
        elif path.startswith("/runs/"):
            self._file(self.runs_root, path.removeprefix("/runs/"))
        else:
            self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")

    def do_POST(self) -> None:
        err = self._check_post_headers()
        if err is not None:
            self._json({"error": err[1]}, err[0])
            return
        if urlparse(self.path).path != "/api/run":
            self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
            return
        try:
            raw_len = int(self.headers.get("Content-Length", "0"))
            if raw_len < 0 or raw_len > _MAX_BODY_BYTES:
                self._json({"error": "invalid Content-Length"}, HTTPStatus.BAD_REQUEST)
                return
            body: object = json.loads(self.rfile.read(raw_len) or b"{}")
            self._json(start_run(self.runs_root, body))
        except (ValueError, TypeError, KeyError) as exc:
            self._json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except (OSError, RuntimeError) as exc:
            self._json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)


def make_handler(runs_root: Path) -> type[BaseHTTPRequestHandler]:
    resolved = runs_root.resolve()

    class BoundViewerHandler(_ViewerHandler):
        runs_root = resolved

    return BoundViewerHandler


def serve(runs_root: Path = REPO_ROOT / "runs", port: int = 8765) -> ThreadingHTTPServer:
    runs_root.mkdir(parents=True, exist_ok=True)
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(runs_root))

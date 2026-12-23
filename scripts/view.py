"""Open the local results viewer (flights, camera replay, metrics, experiment tables).

    uv run python scripts/view.py            # http://127.0.0.1:8765 opens in the browser
    uv run python scripts/view.py --port 9000 --no-browser

Only listens on this computer (127.0.0.1); nothing is uploaded anywhere. Ctrl+C to stop.
"""

import argparse
import io
import sys
import webbrowser
from pathlib import Path

from uavlm.eval.viewer_server import serve
from uavlm.sim.config import REPO_ROOT


def main() -> None:
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--runs", default=str(REPO_ROOT / "runs"))
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    httpd = serve(Path(a.runs), a.port)
    url = f"http://127.0.0.1:{a.port}/"
    print(f"Görüntüleyici: {url}  (durdurmak için Ctrl+C)")
    if not a.no_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()

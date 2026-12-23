import math
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle

from uavlm.interfaces import PlatformLimits, Scenario
from uavlm.runtime.loop import RunRecord

if TYPE_CHECKING:
    from numpy.typing import NDArray

ACCENT: Final[str] = "#284b7a"
FALLBACK: Final[str] = "#b8402f"

EFFECT_METRICS: Final[tuple[tuple[str, str], ...]] = (
    ("success", "görev başarısı"),
    ("tracking_rms_m", "takip RMS [m]"),
    ("envelope_violation_s", "zarf ihlali [s]"),
    ("energy_wh", "enerji [Wh]"),
)


def plot_run(
    rec: RunRecord,
    scenario: Scenario,
    platform: PlatformLimits,
    path: str | Path,
) -> Path:
    c = rec.cols
    pos = np.asarray(c["pos"], dtype=np.float64)
    t = np.asarray(c["t"], dtype=np.float64)
    fig = Figure(figsize=(12, 6.5))
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0.05, 0.08, 0.48, 0.85))
    shown: set[str] = set()
    for tid in dict.fromkeys(x for x in c["ref_traj"] if x):
        line = np.asarray(rec.trajectories[tid], dtype=np.float64)
        ax.plot(
            line[:, 1],
            line[:, 0],
            color="#9aa3ad",
            lw=0.6,
            alpha=0.5,
            label=None if "ref" in shown else "referans rotalar",
        )
        shown.add("ref")
    fb = np.asarray(c["mode"]) == "fallback"
    ax.plot(pos[:, 1], pos[:, 0], color=ACCENT, lw=1.6, label="uçulan yol (gerçek)")
    if fb.any():
        ax.scatter(
            pos[fb, 1],
            pos[fb, 0],
            s=3,
            color=FALLBACK,
            label="loiter (yedek komut)",
            zorder=3,
        )
    for o in scenario.world.objects:
        n, e = o.position_ned[0], o.position_ned[1]
        nofly = "no_fly" in o.tags
        ax.add_patch(
            Circle(
                (e, n),
                o.radius_m,
                color=FALLBACK if nofly else "#555",
                alpha=0.25 if nofly else 0.5,
                ls="--" if nofly else "-",
            )
        )
        ax.annotate(o.name, (e, n), xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax.plot(pos[0, 1], pos[0, 0], "o", color=ACCENT)
    ax.set_aspect("equal")
    ax.set_xlabel("doğu [m]")
    ax.set_ylabel("kuzey [m]")
    ax.set_title(f"{scenario.scenario_id} · {rec.method} · seed {rec.seed}")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.3)

    rows: list[tuple[str, NDArray[np.float64], tuple[float, float] | None]] = [
        ("irtifa [m]", -pos[:, 2], None),
        (
            "hava hızı [m/s]",
            np.asarray(c["airspeed"], dtype=np.float64),
            (platform.v_min_mps, platform.v_max_mps),
        ),
        (
            "yatış [°]",
            np.degrees(np.asarray(c["rpy"], dtype=np.float64)[:, 0]),
            (-math.degrees(platform.bank_max_rad), math.degrees(platform.bank_max_rad)),
        ),
        (
            "uçuş yolu açısı [°]",
            np.degrees(np.asarray(c["gamma"], dtype=np.float64)),
            (
                -math.degrees(platform.descent_angle_max_rad),
                math.degrees(platform.climb_angle_max_rad),
            ),
        ),
    ]
    last_row = len(rows) - 1
    for i, (label, y, lim) in enumerate(rows):
        a = fig.add_axes((0.61, 0.08 + (last_row - i) * 0.225, 0.37, 0.18))
        a.plot(t, y, color=ACCENT, lw=1)
        if lim is not None:
            for v in lim:
                a.axhline(v, color=FALLBACK, lw=0.8, ls="--")
        a.set_ylabel(label, fontsize=8)
        a.grid(alpha=0.3)
        if i < last_row:
            a.set_xticklabels([])
        else:
            a.set_xlabel("zaman [s]")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    return out


def plot_factor_effects(df: pd.DataFrame, out_dir: str | Path) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    factors = sorted(
        {cid.split("=")[0] for cid in df["condition_id"].unique() if "=" in cid and "," not in cid}
    )
    for sc in df["scenario_id"].unique():
        dsc = df[df["scenario_id"] == sc]
        for f in factors:
            col = f"cond_{f}"
            if col not in dsc:
                continue
            sub = dsc[
                (dsc["condition_id"] == "nominal") | dsc["condition_id"].str.startswith(f + "=")
            ]
            fig = Figure(figsize=(4 * len(EFFECT_METRICS), 3.2))
            FigureCanvasAgg(fig)
            axes = fig.subplots(1, len(EFFECT_METRICS))
            for ax, (m, label) in zip(axes, EFFECT_METRICS, strict=True):
                if m not in sub:
                    continue
                for method, g in sub.groupby("method"):
                    agg = g.groupby(col)[m].agg(["mean", "std"]).reset_index().sort_values(col)
                    ax.errorbar(
                        agg[col],
                        agg["mean"],
                        yerr=agg["std"].fillna(0),
                        marker="o",
                        capsize=3,
                        label=str(method),
                    )
                ax.set_xlabel(f)
                ax.set_title(label, fontsize=10)
                ax.grid(alpha=0.3)
            axes[0].legend(fontsize=8)
            fig.suptitle(f"{sc}: {f}", fontsize=11)
            fig.tight_layout()
            p = out / f"{sc}__{f}.png"
            fig.savefig(p, dpi=120)
            paths.append(p)
    return paths

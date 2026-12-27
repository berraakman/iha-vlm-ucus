"""Generate SciencePlots vector PDF figures (Turkish turquoise T5) for the Beamer deck.

Run from repo root: uv run python docs/slides/figs.py
"""

import json
import math
from pathlib import Path
from typing import Final

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scienceplots
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from PIL import Image

_SCIENCEPLOTS_IMPORTED: Final = scienceplots.__name__

ROOT: Final[Path] = Path(__file__).resolve().parents[2]
OUT: Final[Path] = Path(__file__).resolve().parent / "fig"
OUT.mkdir(parents=True, exist_ok=True)

INK: Final[str] = "#1C2424"
ACC: Final[str] = "#00A3A3"
ACC2: Final[str] = "#1F4E5F"
ACC3: Final[str] = "#E08A1E"
MUTE: Final[str] = "#899696"
RULE: Final[str] = "#D2EAE9"

_S3_COND_ORDER: Final[tuple[tuple[str, str], ...]] = (
    ("nominal", "Nominal"),
    ("wind_mps=8", "Rüzgâr\n8 m/s"),
    ("gust_std_mps=2.0", "Hamle\n2 m/s"),
    ("sensor_delay_s=0.2", "Gecikme\n0.2 s"),
    ("mass_scale=1.2", "Kütle\n×1.2"),
    ("drag_scale=1.3", "Sürükleme\n×1.3"),
)


def _setup_style() -> None:
    fira_dir = Path.home() / "Library/texmf/fonts/opentype/public/fira"
    for weight in ("Book", "BookItalic", "SemiBold", "SemiBoldItalic"):
        font_path = fira_dir / f"FiraSans-{weight}.otf"
        if font_path.exists():
            font_manager.fontManager.addfont(str(font_path))
    plt.style.use(["science", "no-latex"])
    plt.rcParams.update(
        {
            "font.family": "Fira Sans",
            "font.size": 8,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.minor.visible": False,
            "ytick.minor.visible": False,
            "legend.frameon": False,
            "savefig.bbox": "tight",
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
        }
    )


def _save(fig: Figure, name: str) -> None:
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def plot_camera_outputs() -> None:
    depot_img = np.asarray(
        Image.open(ROOT / "runs/visual_verify/depo_wind8_OURS-nmpc/camera/CAM-00031000.png")
    )
    field_img = np.asarray(
        Image.open(ROOT / "runs/visual_verify/alan_nom_OURS-nmpc/camera/CAM-00060000.png")
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.0, 2.1))
    ax1.imshow(depot_img)
    ax1.set_title("Depo gözlemi (gimbal kilitli)", fontsize=7.8, fontweight="semibold", pad=5)
    ax1.set_xticks([])
    ax1.set_yticks([])

    ax2.imshow(field_img)
    ax2.set_title("Alan tarama (bulutsuz görüş)", fontsize=7.8, fontweight="semibold", pad=5)
    ax2.set_xticks([])
    ax2.set_yticks([])

    fig.tight_layout(w_pad=0.9)
    _save(fig, "camera_outputs.pdf")


def plot_s1_results() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(5.3, 2.05))
    panels = (
        ("Görev başarısı (%)", (9 / 42 * 100.0, 100.0), ("9/42", "42/42"), 120.0),
        ("Ortalama süre (s)", (137.7, 75.6), ("137.7", "75.6"), 168.0),
        ("Ortalama enerji (Wh)", (11.3, 5.3), ("11.3", "5.3"), 14.0),
    )
    labels = ("Anahtar\nkelime", "VLM\n(Gemma 4)")
    colors = (MUTE, ACC)
    for ax, (title, vals, annots, ymax) in zip(axes, panels, strict=True):
        bars = ax.bar((0, 1), vals, width=0.54, color=colors, edgecolor=INK, linewidth=0.55)
        ax.set_xticks((0, 1), labels, fontsize=7.3)
        ax.set_ylim(0, ymax)
        ax.set_title(title, fontsize=7.8, fontweight="semibold", color=INK, pad=5)
        for bar, txt in zip(bars, annots, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + ymax * 0.03,
                txt,
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="semibold",
                color=INK,
            )
    fig.tight_layout(w_pad=1.0)
    _save(fig, "s1_results.pdf")


def plot_s2_harm() -> None:
    claims = (
        "Depo 250 m\nyanlış yerde",
        "Depo 106 m\nyanlış yerde",
        "Olmayan bina\n(tek kare)",
        "Olmayan bina\n(her kare)",
        "Köprüde\nolmayan bina",
    )
    off_dev = (362, 133, 98, 98, 27)
    on_dev = (48, 7, 0, 87, 27)
    y = np.arange(len(claims))
    h = 0.36

    fig, ax = plt.subplots(figsize=(5.1, 2.5))
    bars_off = ax.barh(
        y - h / 2,
        off_dev,
        height=h,
        color=ACC3,
        edgecolor=INK,
        linewidth=0.45,
        label="Doğrulama kapalı",
    )
    bars_on = ax.barh(
        y + h / 2,
        on_dev,
        height=h,
        color=ACC,
        edgecolor=INK,
        linewidth=0.45,
        label="Doğrulama açık",
    )
    ax.set_yticks(y, claims, fontsize=7.4)
    ax.invert_yaxis()
    ax.set_xlim(0, 505)
    ax.set_xlabel("En büyük yol sapması (m, 10 seed)", fontsize=7.8)
    ax.legend(loc="lower right", fontsize=7.2)

    for i, (bar, val) in enumerate(zip(bars_off, off_dev, strict=True)):
        tag = f"{val} m (zarar 10/10)" if i == 0 else f"{val} m"
        ax.text(
            val + 6,
            bar.get_y() + bar.get_height() / 2,
            tag,
            va="center",
            fontsize=6.9,
            fontweight="semibold" if i == 0 else "normal",
            color=ACC3 if i == 0 else INK,
        )
    for i, (bar, val) in enumerate(zip(bars_on, on_dev, strict=True)):
        tag = f"{val} m (zarar 0/10)" if i == 0 else f"{val} m"
        ax.text(
            val + 6,
            bar.get_y() + bar.get_height() / 2,
            tag,
            va="center",
            fontsize=6.9,
            fontweight="semibold" if i == 0 else "normal",
            color=ACC if i == 0 else INK,
        )
    fig.tight_layout()
    _save(fig, "s2_harm.pdf")


def plot_s3_conditions() -> None:
    df = pd.read_csv(ROOT / "runs/exp_planning_s3_s4_s5_s8/s3_by_condition.csv")
    methods = (
        ("B0", "Düz rota + L1", RULE),
        ("OURS-rule-l1", "L1/PID", MUTE),
        ("OURS-kmpc", "KMPC", ACC2),
        ("OURS-nmpc", "NMPC", ACC),
    )
    cond_keys = [k for k, _ in _S3_COND_ORDER]
    cond_labels = [lbl for _, lbl in _S3_COND_ORDER]
    x = np.arange(len(cond_keys))
    w = 0.19

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.35, 3.15), sharex=True)
    for idx, (m, label, color) in enumerate(methods):
        sub = df[df["method"] == m].groupby("condition_id")["tracking_rms_m_mean"].mean()
        vals = [float(sub.get(k, 0.0)) for k in cond_keys]
        offset = (idx - 1.5) * w
        ax1.bar(x + offset, vals, width=w, color=color, edgecolor=INK, linewidth=0.4, label=label)
    ax1.set_ylabel("Takip RMS (m)", fontsize=7.5)
    ax1.set_ylim(0, 8.8)
    ax1.legend(ncol=4, loc="upper right", fontsize=6.7, handlelength=1.1, columnspacing=0.8)

    depo = df[df["scenario_id"] == "depo_gozlem"]
    b0_nf = depo[depo["method"] == "B0"].set_index("condition_id")["nofly_incursion_s_mean"]
    b0_vals = [float(b0_nf.get(k, 0.0)) for k in cond_keys]
    ax2.bar(
        x - 0.16, b0_vals, width=0.32, color=ACC3, edgecolor=INK, linewidth=0.45, label="Düz rota"
    )
    ax2.bar(
        x + 0.16,
        [0.0] * len(cond_keys),
        width=0.32,
        color=ACC,
        edgecolor=INK,
        linewidth=0.45,
        label="Planlayıcı + NMPC / KMPC / L1: 0.0 s",
    )
    for xi, v in zip(x, b0_vals, strict=True):
        ax2.text(xi - 0.16, v + 0.35, f"{v:.1f}", ha="center", va="bottom", fontsize=6.8, color=INK)
    ax2.set_ylabel("Yasak bölge (s)\ndepo görevi", fontsize=7.5)
    ax2.set_ylim(0, 14.5)
    ax2.set_xticks(x, cond_labels, fontsize=7.2)
    ax2.legend(loc="upper right", fontsize=6.7, handlelength=1.1)
    fig.tight_layout(h_pad=0.6)
    _save(fig, "s3_conditions.pdf")


def plot_s45_cvar() -> None:
    df = pd.read_csv(ROOT / "runs/exp_planning_s3_s4_s5_s8/s4_s5_overall.csv")
    df_cond = pd.read_csv(ROOT / "runs/exp_planning_s3_s4_s5_s8/s4_s5_by_condition.csv")
    order = (
        ("OURS-rule-l1", "Kural"),
        ("OURS-supervised", "Sup."),
        ("OURS-ppo", "PPO"),
        ("OURS-cvar-ppo", "CVaR\nPPO"),
    )
    x = np.arange(len(order))
    w = 0.34

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.45, 2.35))
    means_t = [float(df.loc[df["method"] == m, "mission_time_s_mean"].iloc[0]) for m, _ in order]
    cvars_t = [float(df.loc[df["method"] == m, "mission_time_s_cvar10"].iloc[0]) for m, _ in order]
    ax1.bar(
        x - w / 2, means_t, width=w, color=ACC2, edgecolor=INK, linewidth=0.45, label="Ortalama"
    )
    bars_c = ax1.bar(
        x + w / 2, cvars_t, width=w, color=ACC, edgecolor=INK, linewidth=0.45, label="En kötü %10"
    )
    for bar, v in zip(bars_c, cvars_t, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            v + 4,
            f"{v:.0f}",
            ha="center",
            va="bottom",
            fontsize=6.9,
            fontweight="semibold",
            color=ACC,
        )
    ax1.set_xticks(x, [lbl for _, lbl in order], fontsize=7.3)
    ax1.set_ylabel("Görev süresi (s)", fontsize=7.5)
    ax1.set_ylim(0, 330)
    ax1.set_title("Genel (400 uçuş)", fontsize=7.8, fontweight="semibold")
    ax1.legend(loc="upper right", ncol=2, fontsize=6.5, handlelength=1.1, columnspacing=0.8)

    gust = df_cond[
        (df_cond["scenario_id"] == "alan_tarama") & (df_cond["condition_id"] == "gust_std_mps=2.0")
    ]
    g_energy = [float(gust.loc[gust["method"] == m, "energy_wh_cvar10"].iloc[0]) for m, _ in order]
    g_succ = [float(gust.loc[gust["method"] == m, "success_cvar10"].iloc[0]) for m, _ in order]
    bar_colors = [MUTE, RULE, ACC3, ACC]
    bars_g = ax2.bar(x, g_energy, width=0.55, color=bar_colors, edgecolor=INK, linewidth=0.45)
    for bar, v, sc in zip(bars_g, g_energy, g_succ, strict=True):
        label = f"{v:.1f}\n(zaman aşımı)" if sc < 1.0 else f"{v:.1f}"
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.6,
            label,
            ha="center",
            va="bottom",
            fontsize=6.6,
            fontweight="semibold" if sc < 1.0 or bar is bars_g[-1] else "normal",
            color=ACC if bar is bars_g[-1] else INK,
        )
    ax2.set_xticks(x, [lbl for _, lbl in order], fontsize=7.3)
    ax2.set_ylabel("En kötü %10 enerji (Wh)", fontsize=7.5)
    ax2.set_ylim(0, 34.0)
    ax2.set_title("Alan tarama (2 m/s hamle)", fontsize=7.8, fontweight="semibold")
    fig.tight_layout(w_pad=1.0)
    _save(fig, "s45_cvar.pdf")


def plot_s7_factors() -> None:
    factors = (
        "Önceki rotada kalma",
        "Risk",
        "Manevra zorluğu",
        "Enerji",
        "VLM iddiaları",
        "Gözlem kalitesi",
    )
    explained = (0, 436, 0, 205, 97, 34)
    hidden = (782, 0, 209, 0, 58, 0)
    y = np.arange(len(factors))

    fig, ax = plt.subplots(figsize=(5.1, 2.45))
    ax.barh(
        y, explained, height=0.56, color=ACC, edgecolor=INK, linewidth=0.45, label="Açıklamada var"
    )
    ax.barh(
        y,
        hidden,
        left=explained,
        height=0.56,
        color=ACC3,
        edgecolor=INK,
        linewidth=0.45,
        label="Açıklamada yok",
    )
    for yi, exp, hid in zip(y, explained, hidden, strict=True):
        tot = exp + hid
        txt = f"{tot} ({hid} gizli)" if hid > 0 else f"{tot}"
        ax.text(
            tot + 14,
            float(yi),
            txt,
            va="center",
            fontsize=7.1,
            fontweight="semibold" if hid > 0 else "normal",
            color=ACC3 if hid > 0 else INK,
        )
    ax.set_yticks(y, factors, fontsize=7.4)
    ax.invert_yaxis()
    ax.set_xlim(0, 1010)
    ax.set_xlabel("Kararı değiştiren olay sayısı (12,492 karar)", fontsize=7.7)
    ax.legend(loc="lower right", fontsize=7.3)
    fig.tight_layout()
    _save(fig, "s7_factors.pdf")


def plot_s8_complementarity() -> None:
    gens = ("Dubins3D", "Hybrid A*", "IPOPT", "Flow Match")
    feas = (96.6, 100.0, 47.0, 12.5)
    sel = (64.9, 33.9, 1.2, 0.2)
    x = np.arange(len(gens))
    w = 0.35

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(5.35, 2.25), gridspec_kw={"width_ratios": [1.35, 1]}
    )
    ax1.bar(
        x - w / 2, feas, width=w, color=ACC2, edgecolor=INK, linewidth=0.45, label="Fizibilite (%)"
    )
    ax1.bar(
        x + w / 2, sel, width=w, color=ACC, edgecolor=INK, linewidth=0.45, label="Seçim payı (%)"
    )
    ax1.set_xticks(x, gens, fontsize=6.9)
    ax1.set_ylim(0, 122)
    ax1.set_ylabel("Oran (%)", fontsize=7.5)
    ax1.set_title("Üreteç katkısı", fontsize=7.8, fontweight="semibold")
    ax1.legend(loc="upper right", fontsize=6.7)

    lat_labels = ("Klasik\n+ IPOPT", "Klasik\n+ FM", "Sadece\nFM")
    lat_vals = (88.75, 4.99, 1.91)
    lat_colors = (MUTE, ACC, RULE)
    bars = ax2.bar((0, 1, 2), lat_vals, width=0.55, color=lat_colors, edgecolor=INK, linewidth=0.45)
    for bar, v in zip(bars, lat_vals, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            v + 2.5,
            f"{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="semibold",
            color=ACC if bar is bars[1] else INK,
        )
    ax2.set_xticks((0, 1, 2), lat_labels, fontsize=6.9)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Orta döngü p95 (ms)", fontsize=7.5)
    ax2.set_title("18× daha hızlı", fontsize=7.8, fontweight="semibold")
    fig.tight_layout(w_pad=1.0)
    _save(fig, "s8_complementarity.pdf")


def _load_truth(
    run_name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    path = ROOT / "runs/visual_verify" / run_name / "truth.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    t = np.array([r["t"] for r in rows], dtype=np.float64)
    n = np.array([r["position_ned"][0] for r in rows], dtype=np.float64)
    e = np.array([r["position_ned"][1] for r in rows], dtype=np.float64)
    alt = np.array([-r["position_ned"][2] for r in rows], dtype=np.float64)
    va = np.array([r["airspeed_mps"] for r in rows], dtype=np.float64)
    roll_deg = np.array([math.degrees(r["attitude_rpy"][0]) for r in rows], dtype=np.float64)
    return t, n, e, alt, va, roll_deg


def plot_flight_trajectory() -> None:
    fig, ax = plt.subplots(figsize=(4.4, 3.25))
    tower = Circle(
        (130.0, 330.0), 75.0, facecolor=ACC3, edgecolor=ACC3, alpha=0.22, lw=1.0, ls="--"
    )
    ax.add_patch(tower)

    runs = (
        ("depo_wind8_B0", "Düz rota (yasak 6.0 s)", ACC3, "--", 1.2),
        ("depo_wind8_OURS-cvar-ppo", "CVaR-PPO (0.0 s)", ACC2, "-", 1.15),
        ("depo_wind8_OURS-nmpc", "Dinamik NMPC (0.0 s)", ACC, "-", 1.45),
    )
    for run_name, label, color, ls, lw in runs:
        _, n, e, _, _, _ = _load_truth(run_name)
        ax.plot(e, n, color=color, linestyle=ls, linewidth=lw, label=label, zorder=3)

    label_box = {"boxstyle": "round,pad=0.16", "fc": "white", "ec": "none", "alpha": 0.9}
    landmarks = (
        (0.0, 0.0, "iniş bölgesi", (-230.0, -145.0), False),
        (280.0, 620.0, "depo", (55.0, 600.0), False),
        (-478.0, 180.0, "köprü", (-525.0, 345.0), False),
        (130.0, 330.0, "kule (r=75 m)", (340.0, 265.0), True),
    )
    for e_m, n_m, label, (tx, ty), is_nf in landmarks:
        color = ACC3 if is_nf else INK
        ax.plot(e_m, n_m, "x" if is_nf else "s", color=color, ms=4.5, zorder=5)
        ax.annotate(
            label,
            xy=(e_m, n_m),
            xytext=(tx, ty),
            fontsize=6.8,
            color=color,
            fontweight="semibold" if is_nf else "normal",
            bbox=label_box,
            arrowprops={"arrowstyle": "-", "color": color, "lw": 0.65, "shrinkA": 2, "shrinkB": 3},
            zorder=6,
        )

    ax.set_aspect("equal")
    ax.set_xlim(-640, 820)
    ax.set_ylim(-250, 1140)
    ax.set_xlabel("Doğu (m)", fontsize=7.5)
    ax.set_ylabel("Kuzey (m)", fontsize=7.5)
    ax.legend(
        loc="upper left",
        fontsize=6.5,
        handlelength=1.5,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.9,
    )
    fig.tight_layout()
    _save(fig, "flight_traj.pdf")


def plot_flight_envelope() -> None:
    t_n, _, _, alt_n, va_n, roll_n = _load_truth("depo_wind8_OURS-nmpc")
    t_c, _, _, alt_c, va_c, roll_c = _load_truth("depo_wind8_OURS-cvar-ppo")

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(4.35, 3.25), sharex=True)
    ax1.plot(t_c, alt_c, color=ACC2, lw=1.0, label="CVaR-PPO")
    ax1.plot(t_n, alt_n, color=ACC, lw=1.1, label="Dinamik NMPC")
    ax1.axhline(30.0, color=ACC3, lw=0.8, ls="--")
    ax1.set_ylabel("İrtifa (m)", fontsize=7.2)
    ax1.set_ylim(20, 125)
    ax1.legend(loc="lower right", ncol=2, fontsize=6.5, handlelength=1.3)

    ax2.plot(t_c, va_c, color=ACC2, lw=1.0)
    ax2.plot(t_n, va_n, color=ACC, lw=1.1)
    ax2.axhline(18.0, color=ACC3, lw=0.8, ls="--")
    ax2.axhline(35.0, color=ACC3, lw=0.8, ls="--")
    ax2.set_ylabel("Hava hızı (m/s)", fontsize=7.2)
    ax2.set_ylim(15, 38)

    ax3.plot(t_c, roll_c, color=ACC2, lw=1.0)
    ax3.plot(t_n, roll_n, color=ACC, lw=1.1)
    ax3.axhline(35.0, color=ACC3, lw=0.8, ls="--")
    ax3.axhline(-35.0, color=ACC3, lw=0.8, ls="--")
    ax3.set_ylabel("Yatış (°)", fontsize=7.2)
    ax3.set_xlabel("Zaman (s)", fontsize=7.4)
    ax3.set_ylim(-42, 42)

    fig.tight_layout(h_pad=0.35)
    _save(fig, "flight_envelope.pdf")


def main() -> None:
    _setup_style()
    plot_camera_outputs()
    plot_s1_results()
    plot_s2_harm()
    plot_s3_conditions()
    plot_s45_cvar()
    plot_s7_factors()
    plot_s8_complementarity()
    plot_flight_trajectory()
    plot_flight_envelope()


if __name__ == "__main__":
    main()

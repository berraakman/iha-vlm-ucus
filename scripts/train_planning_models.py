"""Train all learned planning/selection models (S4, S5, S8) and save under runs/models/.

Usage:
    uv run python scripts/train_planning_models.py
    uv run python scripts/train_planning_models.py --rl-steps 8192 --bc-episodes 24 --fm-epochs 120
"""

import argparse
import json
import time
from pathlib import Path

from uavlm.learning import (
    DomainRandomization,
    UavSelectionEnv,
    pretrain_from_rule_selector,
    save_supervised_model,
    train_cvar_ppo,
)
from uavlm.planning import train_flow_matching_generator
from uavlm.sim.config import (
    DEFAULT_PLATFORM,
    REPO_ROOT,
    load_platform,
    load_scenario,
    load_sim_config,
)

SCENARIOS_DIR = REPO_ROOT / "configs" / "scenarios"


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Train Supervised, PPO, CVaR-PPO selectors and S8 Flow Matching generator."
    )
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "runs" / "models")
    ap.add_argument("--bc-episodes", type=int, default=24)
    ap.add_argument("--bc-epochs", type=int, default=60)
    ap.add_argument("--rl-steps", type=int, default=8192)
    ap.add_argument("--fm-episodes-per-scen", type=int, default=5)
    ap.add_argument("--fm-epochs", type=int, default=120)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = load_platform(DEFAULT_PLATFORM)
    cfg = load_sim_config(DEFAULT_PLATFORM)
    scenarios = [
        load_scenario(SCENARIOS_DIR / "depo_gozlem.yaml"),
        load_scenario(SCENARIOS_DIR / "alan_tarama.yaml"),
        load_scenario(SCENARIOS_DIR / "waypoints_manual.yaml"),
    ]
    summary: dict[str, object] = {
        "seed": args.seed,
        "scenarios": [s.scenario_id for s in scenarios],
    }

    t0 = time.perf_counter()
    print(
        f"[1/4] Collecting {args.bc_episodes} expert episodes & training SupervisedSelectorNet...",
        flush=True,
    )
    pre = pretrain_from_rule_selector(
        scenarios,
        p,
        cfg,
        episodes=args.bc_episodes,
        epochs=args.bc_epochs,
        seed=args.seed,
    )
    sup_path = save_supervised_model(pre.model, out_dir / "selector_supervised.pt")
    dt_sup = time.perf_counter() - t0
    summary["supervised"] = {
        "samples": pre.samples,
        "final_loss": round(pre.final_loss, 4),
        "train_accuracy": round(pre.train_accuracy, 4),
        "wall_s": round(dt_sup, 2),
        "path": str(sup_path),
    }
    print(
        f"      samples={pre.samples}, loss={pre.final_loss:.4f}, "
        f"acc={pre.train_accuracy:.3f} ({dt_sup:.1f} s)",
        flush=True,
    )

    t0 = time.perf_counter()
    print(
        f"[2/4] Training Standard RecurrentPPO ({args.rl_steps} steps, cvar_weight=0.0)...",
        flush=True,
    )
    env_ppo = UavSelectionEnv(scenarios, p, cfg, randomization=DomainRandomization(enabled=True))
    ppo = train_cvar_ppo(
        env_ppo,
        total_timesteps=args.rl_steps,
        cvar_weight=0.0,
        n_steps=256,
        batch_size=128,
        seed=args.seed,
        bc_dataset=pre.dataset,
        bc_epochs=18,
    )
    ppo_path = out_dir / "selector_ppo.zip"
    ppo.save(str(ppo_path))
    dt_ppo = time.perf_counter() - t0
    summary["ppo"] = {
        "timesteps": args.rl_steps,
        "cvar_weight": 0.0,
        "wall_s": round(dt_ppo, 2),
        "path": str(ppo_path),
    }
    print(f"      saved -> {ppo_path.name} ({dt_ppo:.1f} s)", flush=True)

    t0 = time.perf_counter()
    print(
        f"[3/4] Training CVaR-RecurrentPPO ({args.rl_steps} steps, alpha=0.1, cvar_weight=0.8)...",
        flush=True,
    )
    env_cvar = UavSelectionEnv(scenarios, p, cfg, randomization=DomainRandomization(enabled=True))
    cvar_ppo = train_cvar_ppo(
        env_cvar,
        total_timesteps=args.rl_steps,
        alpha=0.1,
        cvar_weight=0.8,
        n_steps=256,
        batch_size=128,
        seed=args.seed + 100,
        bc_dataset=pre.dataset,
        bc_epochs=18,
    )
    cvar_path = out_dir / "selector_cvar_ppo.zip"
    cvar_ppo.save(str(cvar_path))
    dt_cvar = time.perf_counter() - t0
    summary["cvar_ppo"] = {
        "timesteps": args.rl_steps,
        "alpha": 0.1,
        "cvar_weight": 0.8,
        "wall_s": round(dt_cvar, 2),
        "path": str(cvar_path),
    }
    print(f"      saved -> {cvar_path.name} ({dt_cvar:.1f} s)", flush=True)

    t0 = time.perf_counter()
    print(
        f"[4/4] Training S8 FlowMatchingTrajectoryGenerator ({args.fm_epochs} epochs)...",
        flush=True,
    )
    fm_res = train_flow_matching_generator(
        scenarios,
        p,
        cfg,
        episodes_per_scenario=args.fm_episodes_per_scen,
        epochs=args.fm_epochs,
        seed=args.seed,
    )
    fm_path = fm_res.generator.save(out_dir / "flow_matching.pt")
    dt_fm = time.perf_counter() - t0
    summary["flow_matching"] = {
        "samples": fm_res.samples,
        "final_loss": round(fm_res.final_loss, 5),
        "epochs": args.fm_epochs,
        "wall_s": round(dt_fm, 2),
        "path": str(fm_path),
    }
    print(
        f"      samples={fm_res.samples}, loss={fm_res.final_loss:.5f} ({dt_fm:.1f} s)",
        flush=True,
    )

    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"All models trained and saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()

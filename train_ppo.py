"""Flat masked-PPO baseline for Seven Wonders (thesis Section 4.1).

The defaults are the thesis protocol: shaped margin reward, a constant learning
rate, and training until the convergence criterion of Section 5.2 is met
(window 60, minimum slope 0.4 VP per 1M steps, patience 3, cap 10M steps). The
best checkpoint is then scored on 300 frozen games at base seed 1,000,000.

Full baseline run, one seed:
    python train_ppo.py --seed 0 --run-dir runs/flat_conv_seed0

Quick smoke test:
    python train_ppo.py --seed 0 --timesteps 4096 --n-envs 2 --eval-episodes 5 \
        --final-eval-games 4 --run-dir runs/smoke
"""

from __future__ import annotations

import argparse
import csv
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from seven_wonders_eval.convergence import (DEFAULT_MIN_SLOPE, DEFAULT_PATIENCE,
                                            DEFAULT_WINDOW, ConvergenceDetector)
from seven_wonders_rl import ShapedMarginReward, margin_potential
from seven_wonders_rl.env import SevenWondersEnv


def constant_schedule(value: float) -> Callable[[float], float]:
    """Flat learning rate.

    Required for any run-to-convergence protocol: a linearly decayed rate makes
    every curve flatten near its budget because the step size went to zero, so
    "converged" would measure the schedule rather than the policy.
    """

    def schedule(progress_remaining: float) -> float:
        return value

    return schedule


def linear_schedule(start: float, end: float) -> Callable[[float], float]:
    """SB3 learning-rate schedule: linear from start to end over training."""

    def schedule(progress_remaining: float) -> float:
        return end + progress_remaining * (start - end)

    return schedule


def make_vec_env(thunks: list, kind: str):
    """Wrap env thunks in the requested vectorisation.

    ``dummy`` steps every environment sequentially inside one process, so eight
    environments occupy one core. That is fine on a workstation and is what the
    published runs used; on a 128-core compute node it wastes the machine, since
    this environment is CPU-bound in the Python game engine rather than in the
    network.

    ``subproc`` gives each environment its own process. Rollout collection is
    then genuinely parallel while ``n_envs``, ``n_steps`` and the rollout-buffer
    layout are untouched, so the algorithm and its hyperparameters are unchanged
    and results stay comparable - only wall-clock time differs.

    ``fork`` is required rather than SB3's default start method: the thunks are
    closures and cannot be pickled, which is what ``spawn``/``forkserver`` would
    need. That makes ``subproc`` POSIX-only, hence ``dummy`` remains the default.
    """
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    if kind == "dummy":
        return DummyVecEnv(thunks)
    import multiprocessing

    if "fork" not in multiprocessing.get_all_start_methods():
        raise SystemExit(
            "--vec-env subproc needs the 'fork' start method, which this platform "
            "(likely Windows) does not provide. The env thunks are closures and "
            "cannot be pickled for spawn/forkserver. Use --vec-env dummy locally; "
            "subproc is for the Linux compute nodes."
        )
    return SubprocVecEnv(thunks, start_method="fork")


def limit_torch_threads(threads: int) -> int:
    """Pin torch's intra-op thread count.

    Left alone, torch sizes its pool from the visible core count. On a compute
    node that means ~128 threads fighting over a 512x256 MLP whose per-batch
    work is far too small to amortise the synchronisation, and it oversubscribes
    the cores the environment workers need. One thread per process is the right
    default here; the parallelism that pays is across environments.
    """
    import torch

    torch.set_num_threads(max(int(threads), 1))
    return torch.get_num_threads()


def resolve_device(requested: str = "auto") -> str:
    """Resolve 'auto'|'cuda'|'cpu' to a concrete device, warning on fallback."""
    import torch

    if requested == "cpu":
        return "cpu"
    cuda_ok = torch.cuda.is_available()
    if requested == "cuda" and not cuda_ok:
        print(
            "WARNING: --device cuda requested but CUDA is unavailable "
            f"(torch {torch.__version__}). Falling back to CPU. Install a CUDA "
            "build, e.g. pip install torch --index-url "
            "https://download.pytorch.org/whl/cu128"
        )
        return "cpu"
    return "cuda" if cuda_ok else "cpu"


def describe_device(device: str) -> str:
    """Human-readable device label for the startup banner."""
    import torch

    if device == "cuda" and torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        return f"CUDA - {name} ({vram:.0f} GB), torch {torch.__version__}"
    return f"CPU (torch {torch.__version__}) - no GPU acceleration"


def find_latest_checkpoint(run_dir: Path) -> tuple[Path | None, int]:
    """Newest ``seven_wonders_ppo_<N>_steps.zip`` in the run dir, and its step count.

    Returns ``(None, 0)`` when there is nothing to resume from.
    """
    candidates: list[tuple[int, Path]] = []
    for path in (run_dir / "checkpoints").glob("seven_wonders_ppo_*_steps.zip"):
        try:
            candidates.append((int(path.stem.split("_")[-2]), path))
        except (IndexError, ValueError):
            continue
    if not candidates:
        return None, 0
    steps, path = max(candidates)
    return path, steps


def load_eval_history(run_dir: Path, up_to_step: int) -> tuple[list[dict], float]:
    """Reload a previous run's eval curve so resuming appends instead of truncating.

    Rows beyond ``up_to_step`` are dropped: they describe a trajectory the
    resumed checkpoint never lived through, so keeping them would splice two
    different training runs into one curve.
    """
    path = run_dir / "eval_history.csv"
    if not path.exists():
        return [], -float("inf")
    history: list[dict] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            row = {
                "timesteps": int(raw["timesteps"]),
                "mean_margin": float(raw["mean_margin"]),
                "std_margin": float(raw["std_margin"]),
                "win_rate": float(raw["win_rate"]),
            }
            if row["timesteps"] <= up_to_step:
                history.append(row)
    best = max((row["mean_margin"] for row in history), default=-float("inf"))
    return history, best


def _git_revision() -> dict:
    """Best-effort capture of the exact code version producing this run."""
    import subprocess

    def run(*cmd: str) -> str | None:
        try:
            return subprocess.check_output(
                cmd, cwd=Path(__file__).parent, stderr=subprocess.DEVNULL, text=True
            ).strip()
        except Exception:
            return None

    dirty = run("git", "status", "--porcelain")
    return {
        "commit": run("git", "rev-parse", "HEAD"),
        "branch": run("git", "rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(dirty) if dirty is not None else None,
    }


def capture_run_config(
    args,
    *,
    device: str,
    gamma: float,
    run_dir: Path,
    resumed_from: str | None = None,
    resumed_steps: int = 0,
) -> dict:
    """Write a self-documenting run_config.json so every metrics folder is
    traceable to its exact code version, hyperparameters, and environment.

    Kept next to the metrics (local-only, since runs/ is gitignored) - this is
    the reproducibility record for the thesis's numbers.
    """
    import platform
    import sys
    from datetime import datetime, timezone
    from importlib.metadata import PackageNotFoundError, version

    import torch

    def pkg(name: str) -> str | None:
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    config = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hyperparameters": {
            "seed": args.seed,
            "timesteps": args.timesteps,
            "n_envs": args.n_envs,
            "vec_env": args.vec_env,
            "torch_threads": args.torch_threads,
            "reward": "shaped",
            "gamma": gamma,
            "players": args.players,
            "agent_seat": args.agent_seat,
            "wonders": args.wonders,
            "learning_rate": ("constant 3e-4" if args.lr == "constant" else [3e-4, 3e-5]),
            "patience": args.patience,
            "convergence_window": args.window,
            "convergence_min_slope": args.min_slope,
            "n_steps": 256,
            "batch_size": 256,
            "n_epochs": 8,
            "gae_lambda": 0.95,
            "clip_range": 0.2,
            "ent_coef": 0.02,
            "vf_coef": 0.5,
            "max_grad_norm": 0.5,
            "net_arch": {"pi": [512, 256], "vf": [512, 256]},
        },
        "eval": {"eval_freq": args.eval_freq, "eval_episodes": args.eval_episodes,
                 "final_eval_games": args.final_eval_games},
        # A resumed run is NOT bit-identical to an uninterrupted one: SB3
        # restores policy + optimizer, but not in-flight env states or the
        # rollout buffer. Recorded so thesis numbers can be labelled honestly.
        "resume": {"resumed_from": resumed_from, "resumed_at_steps": resumed_steps},
        "code_version": _git_revision(),
        "environment": {
            "device": device,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": pkg("torch"),
            "torch_cuda": torch.version.cuda,
            "numpy": pkg("numpy"),
            "gymnasium": pkg("gymnasium"),
            "stable_baselines3": pkg("stable_baselines3"),
            "sb3_contrib": pkg("sb3_contrib"),
        },
    }
    (run_dir / "run_config.json").write_text(
        __import__("json").dumps(config, indent=2), encoding="utf-8"
    )
    return config


def make_env(
    seed: int,
    player_count: int = 3,
    agent_seat: int = 0,
    wonder_mode: str = "random",
    gamma: float = 1.0,
) -> Callable[[], SevenWondersEnv]:
    """Environment thunk for ``DummyVecEnv``/``SubprocVecEnv``."""

    def thunk() -> SevenWondersEnv:
        return SevenWondersEnv(
            player_count=player_count,
            agent_seat=agent_seat,
            wonder_mode=wonder_mode,
            reward_fn=ShapedMarginReward(gamma=gamma),
            seed=seed,
        )

    return thunk


@dataclass
class EvalResult:
    """Deterministic evaluation summary; rewards are terminal score margins."""

    rewards: list[float] = field(default_factory=list)

    @property
    def mean(self) -> float:
        return float(np.mean(self.rewards)) if self.rewards else float("nan")

    @property
    def std(self) -> float:
        return float(np.std(self.rewards)) if self.rewards else float("nan")

    @property
    def win_rate(self) -> float:
        return float(np.mean([r > 0 for r in self.rewards])) if self.rewards else float("nan")


def evaluate(
    model,
    episodes: int = 20,
    seed: int = 10_000,
    player_count: int = 3,
    agent_seat: int = 0,
    wonder_mode: str = "random",
) -> EvalResult:
    """Play ``episodes`` deterministic games; report the terminal score margin
    (independent of the training reward)."""
    env = SevenWondersEnv(
        player_count=player_count, agent_seat=agent_seat, wonder_mode=wonder_mode
    )
    result = EvalResult()
    for episode in range(episodes):
        obs, info = env.reset(seed=seed + episode)
        done = False
        while not done:
            mask = info["action_mask"].astype(bool)
            action, _ = model.predict(obs, deterministic=True, action_masks=mask)
            obs, _, done, _, info = env.step(int(action))
        result.rewards.append(margin_potential(env.game, agent_seat))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a MaskablePPO baseline.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timesteps", type=int, default=10_000_000,
                        help="step cap; the run normally stops by the convergence criterion")
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--players", type=int, default=3)
    parser.add_argument("--agent-seat", type=int, default=0)
    parser.add_argument("--wonders", choices=("random", "day", "night"), default="random")
    parser.add_argument("--gamma", type=float, default=1.0,
                        help="discount, also the shaping factor of the reward")
    parser.add_argument("--eval-freq", type=int, default=20_000, help="in total env steps")
    parser.add_argument("--eval-episodes", type=int, default=50)
    parser.add_argument("--checkpoint-freq", type=int, default=25_000)
    parser.add_argument("--resume", action="store_true",
                        help="continue from the newest checkpoint in the run dir")
    parser.add_argument("--run-dir", default=None, help="default: runs/ppo_seed<seed>")
    parser.add_argument("--final-eval-games", type=int, default=300,
                        help="harness games for the frozen final win-rate table")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"),
                        help="auto uses CUDA when available (default)")
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE,
                        help="stop after N consecutive trailing windows that rule out "
                             "further improvement (0 disables; pair with --lr constant)")
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW,
                        help="evaluations in the trailing convergence regression")
    parser.add_argument("--min-slope", type=float, default=DEFAULT_MIN_SLOPE,
                        help="improvement rate (VP of margin per 1M steps) below "
                             "which the run counts as converged")
    parser.add_argument("--lr", choices=("linear", "constant"), default="constant",
                        help="constant is required for run-to-convergence")
    parser.add_argument("--vec-env", choices=("dummy", "subproc"), default="dummy",
                        help="subproc gives each environment its own process "
                             "(POSIX only); identical hyperparameters, parallel "
                             "rollout collection")
    parser.add_argument("--torch-threads", type=int, default=1,
                        help="torch intra-op threads; 1 avoids oversubscribing the "
                             "cores the environment workers need")
    parser.add_argument("--no-progress-bar", action="store_true",
                        help="disable the live tqdm progress bar (keep periodic table logs)")
    args = parser.parse_args()

    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback

    device = resolve_device(args.device)

    gamma = args.gamma
    run_dir = Path(args.run_dir) if args.run_dir else Path("runs") / f"ppo_seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 64)
    print("Seven Wonders - MaskablePPO training")
    print(f"  device        : {describe_device(device)}")
    print(f"  vectorisation : {args.vec_env}  ({limit_torch_threads(args.torch_threads)} torch thread(s))")
    print(f"  reward        : shaped margin (gamma={gamma})")
    print(f"  timesteps     : {args.timesteps:,}   envs: {args.n_envs}   seed: {args.seed}")
    print(f"  players       : {args.players} (agent seat {args.agent_seat}, wonders={args.wonders})")
    print(f"  eval          : every {args.eval_freq:,} steps x {args.eval_episodes} games")
    print(f"  run dir       : {run_dir}")
    print(f"  tensorboard   : tensorboard --logdir {run_dir / 'tensorboard'}")

    checkpoint_path, resumed_steps = (None, 0)
    if args.resume:
        checkpoint_path, resumed_steps = find_latest_checkpoint(run_dir)
        if checkpoint_path is None:
            print("  resume        : no checkpoint found - starting from scratch")
        else:
            print(f"  resume        : {checkpoint_path.name} at {resumed_steps:,} steps")
    elif find_latest_checkpoint(run_dir)[0] is not None:
        # Never start a second trajectory on top of an existing one.
        raise SystemExit(
            f"{run_dir} already holds checkpoints from a previous run.\n"
            "Pass --resume to continue it, or use a fresh --run-dir "
            "(or delete the directory) to start over."
        )

    config = capture_run_config(
        args, device=device, gamma=gamma, run_dir=run_dir,
        resumed_from=str(checkpoint_path) if checkpoint_path else None,
        resumed_steps=resumed_steps,
    )
    sha = (config["code_version"]["commit"] or "unknown")[:10]
    dirty = config["code_version"]["dirty"]
    print(f"  code version  : {sha}{' (dirty)' if dirty else ''}  -> run_config.json")
    print("=" * 64)

    vec_env = make_vec_env(
        [
            make_env(
                seed=args.seed * 1000 + i,
                player_count=args.players,
                agent_seat=args.agent_seat,
                wonder_mode=args.wonders,
                gamma=gamma,
            )
            for i in range(args.n_envs)
        ],
        args.vec_env,
    )

    if checkpoint_path is not None:
        # Restores policy weights, optimizer state and the LR-schedule position.
        model = MaskablePPO.load(
            checkpoint_path,
            env=vec_env,
            device=device,
            tensorboard_log=str(run_dir / "tensorboard"),
        )
    else:
        model = MaskablePPO(
            "MultiInputPolicy",
            vec_env,
            seed=args.seed,
            learning_rate=(constant_schedule(3e-4) if args.lr == "constant"
                           else linear_schedule(3e-4, 3e-5)),
            n_steps=256,
            batch_size=256,
            n_epochs=8,
            gamma=gamma,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.02,
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs={"net_arch": {"pi": [512, 256], "vf": [512, 256]}},
            tensorboard_log=str(run_dir / "tensorboard"),
            device=device,
            verbose=1,
        )

    # Seeded from the reloaded curve, not left at nan: a resumed session that
    # never beats the earlier peak would otherwise report "best margin nan"
    # and the final evaluation banner would say nothing useful.
    best_mean_holder = [load_eval_history(run_dir, resumed_steps)[1]]
    converged_holder = [0]

    class EvalHistoryCallback(BaseCallback):
        """Periodic deterministic evaluation; tracks the best model + CSV history."""

        def __init__(self) -> None:
            super().__init__(verbose=1)
            # On resume, carry the previous curve forward: rewriting from an
            # empty list would truncate everything before the checkpoint.
            self.history, self.best_mean = load_eval_history(run_dir, resumed_steps)
            self.convergence = ConvergenceDetector(args.patience, args.window,
                                                   args.min_slope)
            # Replay the reloaded curve so a resume continues the convergence
            # test rather than restarting it.
            self.convergence.seed((row["timesteps"], row["mean_margin"])
                                  for row in self.history)
            self._next_eval = (
                (resumed_steps // args.eval_freq + 1) * args.eval_freq
                if resumed_steps
                else args.eval_freq
            )

        def _on_step(self) -> bool:
            if self.num_timesteps < self._next_eval:
                return True
            self._next_eval += args.eval_freq
            result = evaluate(
                self.model,
                episodes=args.eval_episodes,
                seed=args.seed + 10_000 + self.num_timesteps,
                player_count=args.players,
                agent_seat=args.agent_seat,
                wonder_mode=args.wonders,
            )
            row = {
                "timesteps": self.num_timesteps,
                "mean_margin": result.mean,
                "std_margin": result.std,
                "win_rate": result.win_rate,
            }
            self.history.append(row)
            if self.verbose:
                pct = 100.0 * self.num_timesteps / args.timesteps
                # Throughput/ETA must count only steps trained in THIS session,
                # otherwise resumed steps inflate the rate.
                session_steps = self.num_timesteps - resumed_steps
                fps = session_steps / max(time.perf_counter() - train_started, 1e-9)
                eta_min = (args.timesteps - self.num_timesteps) / max(fps, 1e-9) / 60.0
                print(
                    f"[{pct:5.1f}%  {self.num_timesteps:>8,}/{args.timesteps:,} steps"
                    f"  {fps:5.0f} steps/s  ETA {eta_min:5.1f} min]  "
                    f"eval margin {result.mean:+.2f} (std {result.std:.2f}), "
                    f"win rate {result.win_rate:.3f}  "
                    f"(best {max(self.best_mean, result.mean):+.2f})"
                )
            if result.mean > self.best_mean:
                self.best_mean = result.mean
                best_mean_holder[0] = result.mean
                self.model.save(run_dir / "best_model")
            # Best-model selection stays on the raw margin (the 300-game harness
            # re-scores it anyway); stopping uses a trailing regression, because
            # a single 50-game evaluation is far too noisy to end a run on.
            # Persist BEFORE deciding to stop: the evaluation that triggers
            # convergence is the one that documents it, and returning early
            # would drop it from the curve.
            with (run_dir / "eval_history.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                writer.writeheader()
                writer.writerows(self.history)
            if self.convergence.update(self.num_timesteps, result.mean):
                print(f"CONVERGED at {self.num_timesteps:,} steps: "
                      f"{self.convergence.reason()}.")
                converged_holder[0] = int(self.num_timesteps)
                return False
            return True

    remaining = max(args.timesteps - resumed_steps, 0)
    if remaining == 0:
        raise SystemExit(
            f"Checkpoint is already at {resumed_steps:,} steps of the requested "
            f"{args.timesteps:,}. Raise --timesteps to train further."
        )

    callbacks = [
        EvalHistoryCallback(),
        CheckpointCallback(
            save_freq=max(args.checkpoint_freq // args.n_envs, 1),
            save_path=str(run_dir / "checkpoints"),
            name_prefix="seven_wonders_ppo",
        ),
    ]

    train_started = time.perf_counter()
    model.learn(
        total_timesteps=remaining,
        callback=callbacks,
        # Continue the global step counter (and the TensorBoard x-axis) rather
        # than restarting it at zero.
        reset_num_timesteps=resumed_steps == 0,
        progress_bar=not args.no_progress_bar,
    )
    elapsed = time.perf_counter() - train_started
    model.save(run_dir / "final_model")
    if converged_holder[0]:
        (run_dir / "converged.json").write_text(
            __import__("json").dumps({"converged_at_steps": converged_holder[0],
                                      "patience_evals": args.patience,
                                      "window": args.window,
                                      "min_slope": args.min_slope,
                                      "eval_freq": args.eval_freq}, indent=2),
            encoding="utf-8")
        print(f"convergence recorded at {converged_holder[0]:,} steps")
    # Actual steps, not the request: an early stop on convergence trains fewer.
    trained = int(model.num_timesteps) - resumed_steps
    print(f"trained {trained:,} steps in {elapsed:.0f}s ({trained / elapsed:.0f} steps/s)")

    # Frozen final numbers via the measurement harness (win rate + CIs).
    from seven_wonders_eval import aggregate, evaluate_policy
    from seven_wonders_eval.policies import SB3ModelPolicy
    from seven_wonders_eval.report import records_to_csv, summary_to_csv, summary_to_markdown

    # Name the results after the run directory, not after reward+seed: a custom
    # --run-dir would otherwise label every variant "ppo_shaped_seed0" in its
    # own summary CSV. For the default run dir the two names are identical, so
    # the frozen baseline's files keep their existing labels.
    # Report the best evaluated checkpoint, not the last one. Selection used
    # eval seeds `seed + 10_000 + step`; the harness below uses base_seed
    # 1_000_000, so the two never share a deal and selection cannot inflate the
    # published number.
    best_path = run_dir / "best_model.zip"
    if best_path.exists():
        best = MaskablePPO.load(best_path, device=device)
        print(f"evaluating best checkpoint (best eval margin {best_mean_holder[0]:+.2f})")
    else:
        best = model
        print("no best checkpoint saved (run too short) - evaluating final weights")
    policy = SB3ModelPolicy(best, name=run_dir.name)
    records = evaluate_policy(
        policy,
        games=args.final_eval_games,
        base_seed=1_000_000,
        player_count=args.players,
        agent_seat=args.agent_seat,
        wonder_mode=args.wonders,
    )
    summaries = aggregate(records)
    records_to_csv(records, run_dir / "final_eval_games.csv")
    summary_to_csv(summaries, run_dir / "final_eval_summary.csv", policy.name)
    markdown = summary_to_markdown(summaries, policy.name, args.final_eval_games)
    (run_dir / "final_eval_summary.md").write_text(markdown + "\n", encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()

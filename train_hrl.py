"""Hierarchical training in three phases (thesis Section 4.5).

    # A: goal-conditioned worker under scripted goals, to convergence
    python train_hrl.py --phase A --seed 0 --run-dir runs/hrl_conv_seed0
    # Gate G-A on the phase-A worker (Section 4.6)
    python train_hrl.py --phase gate --run-dir runs/hrl_conv_seed0
    # B: manager on the SMDP over the frozen worker, to convergence
    python train_hrl.py --phase B --seed 0 --run-dir runs/hrl_conv_seed0
    # C: alternating fine-tuning, fixed length of 2M steps
    python train_hrl.py --phase C --seed 0 --run-dir runs/hrl_conv_seed0
    # Nine-arm evaluation on the frozen harness (300 games, base seed 1,000,000)
    python train_hrl.py --phase eval --run-dir runs/hrl_conv_seed0

The defaults are the thesis protocol: a constant learning rate, phases A and B
stopped by the convergence criterion of Section 5.2 (cap 10M steps each), and
phase C run for 2M steps without a convergence test. The phases share one run
directory and one cumulative ``phase_budget.json`` ledger, whose sum is the
x-axis of the learning curves.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from seven_wonders_hrl.goals import GOALS
from seven_wonders_hrl.manager_env import ManagerEnv
from seven_wonders_hrl.policies import (
    HierarchicalPolicy,
    ScriptedManagerPolicy,
    WorkerPolicy,
)
from seven_wonders_hrl.schedules import (DEFAULT_K, AgeSchedule, EpisodeUniform,
                                         Mixed)
from seven_wonders_hrl.worker_env import GoalConditionedEnv
from seven_wonders_eval.convergence import (DEFAULT_MIN_SLOPE, DEFAULT_PATIENCE,
                                            DEFAULT_WINDOW,
                                            ConvergenceDetector)
from train_ppo import (constant_schedule, describe_device, limit_torch_threads,
                       linear_schedule, make_vec_env, resolve_device)

# Step budgets per phase: a 10M safety cap for the converging phases A and B,
# and the fixed length of phase C.
PHASE_STEPS = {"A": 10_000_000, "B": 10_000_000, "C": 2_000_000}


def worker_env_thunk(seed: int, alpha: float, k: int, goals, players: int, wonders: str,
                     normalize: bool = True):
    def thunk() -> GoalConditionedEnv:
        return GoalConditionedEnv(
            schedule=Mixed(k, goals), alpha=alpha, normalize_reward=normalize,
            k=k, goals=goals, player_count=players, wonder_mode=wonders, seed=seed,
        )

    return thunk


def manager_env_thunk(worker: WorkerPolicy, seed: int, k: int, goals,
                      players: int, wonders: str):
    def thunk() -> ManagerEnv:
        return ManagerEnv(worker, k=k, goals=goals, player_count=players,
                          wonder_mode=wonders, seed=seed)

    return thunk


def env_side_device(args, device: str) -> str:
    """Device for a model that is executed *inside* the vectorised envs.

    ``SubprocVecEnv`` forks (the thunks are closures and cannot be pickled for
    spawn), and a CUDA-resident model touched inside a forked child raises
    "Cannot re-initialize CUDA in forked subprocess" on its very first step.
    Phase A never meets this because its env holds no model at all; phases B
    and C embed one, so theirs stays CPU-resident while the model being
    *trained* keeps the requested device. The embedded model is forward-only at
    batch 1, where the GPU has nothing to offer anyway.
    """
    return "cpu" if args.vec_env == "subproc" and device == "cuda" else device


def swap_env(model, new_env) -> None:
    """Give ``model`` a new vectorised env, closing the one it had.

    Phase C rebuilds the env at the start of every block, and under
    ``--vec-env subproc`` each rebuild forks ``n_envs`` worker processes.
    ``set_env()`` only rebinds the attribute -- it never shuts the old workers
    down -- so without this they accumulate for the whole phase: 80 blocks x 8
    workers, each holding an interpreter, an env and an embedded model, until
    the job runs out of memory.
    """
    old = model.get_env()
    model.set_env(new_env)
    if old is not None and old is not new_env:
        try:
            old.close()
        except Exception:      # a half-built env must not mask a real error
            pass


def cpu_mirror(model):
    """A CPU copy of a model that is being trained on another device.

    Phase C alternates which network is learning, so whichever one is currently
    embedded in the envs has to be mirrored fresh each block from the live
    weights - moving the real model would strip the trainer of its device.
    """
    import io

    buffer = io.BytesIO()
    model.save(buffer)
    buffer.seek(0)
    return type(model).load(buffer, device="cpu")


def record_budget(run_dir: Path, phase: str, steps: int, absolute: bool = False) -> dict:
    """Update the step ledger (``phase_budget.json``) of the run.

    ``absolute`` SETS the phase's total instead of adding to it. A resumable
    phase must use it: an interrupted session never reaches this call, so its
    steps are never recorded, and adding only the resumed session's delta
    would under-report the budget.
    """
    path = run_dir / "phase_budget.json"
    ledger = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    ledger[phase] = steps if absolute else ledger.get(phase, 0) + steps
    ledger["total"] = sum(v for k, v in ledger.items() if k != "total")
    path.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    return ledger


def evaluate_arm(policy, games: int, base_seed: int, players: int, wonders: str,
                 agent_seat: int = 0):
    """Score any HRL arm through the frozen harness - same instrument as flat.

    ``agent_seat`` exists for the robustness slice: the flat harness has
    always been able to move the agent off seat 0, and the comparison is only
    meaningful if both arms can be moved the same way.
    """
    from seven_wonders_eval import aggregate, evaluate_policy

    records = evaluate_policy(policy, games=games, base_seed=base_seed,
                              player_count=players, wonder_mode=wonders,
                              agent_seat=agent_seat)
    summaries = {s.name: s for s in aggregate(records)}
    return records, summaries


def lr_for(args, start: float = 3e-4, end: float = 3e-5):
    """Learning rate honouring ``--lr``.

    ``constant`` is what a run-to-convergence protocol needs: under the linear
    decay every curve flattens at its budget because the step size vanished, so
    a convergence test would measure the schedule, not the policy.
    """
    return constant_schedule(start) if args.lr == "constant" else linear_schedule(start, end)


class HRLEvalCallback:
    """Periodic win-rate evaluation for any phase, on one cumulative axis.

    Without this an HRL run has no learning curve, and the learning curves of
    the thesis (Figure 6.1) could not be drawn for the hierarchy.

    Two things make the axis comparable to the flat baseline's:

    * ``offset`` - steps already spent in earlier phases, read from the budget
      ledger, so phase B does not restart the x-axis at zero;
    * ``steps_per_call`` - the manager's step is K engine rounds, so its
      internal counter is multiplied back into environment steps.

    During phase A no manager exists, so every phase-A point scores the worker
    under one goal drawn uniformly per episode (the reference policy of
    ``phase_a``).
    """

    def __init__(self, run_dir, args, goals, phase, policy_factory,
                 offset: int = 0, steps_per_call: int = 1, best_name: str | None = None):
        from stable_baselines3.common.callbacks import BaseCallback

        self.run_dir, self.args, self.goals, self.phase = run_dir, args, goals, phase
        self.policy_factory = policy_factory
        self.offset, self.steps_per_call = offset, steps_per_call
        # Rows already on disk for this phase, so an interrupted run appends to
        # its curve instead of truncating it.
        self.history = self._load_existing(phase)
        # Next eval is one interval past the furthest point already recorded
        # for this phase, expressed in this phase's own step counter.
        done = [int(float(r["env_steps"])) - offset for r in self.history] or [0]
        self._next = max(done) + args.eval_freq
        self._base = BaseCallback
        # Mirrors train_ppo.py's best-model tracking. Without it the HRL arm is
        # judged only on its final weights while the flat baseline gets to keep
        # its peak, which is an asymmetry in the comparison rather than a
        # property of either method. It also matters because a worker whose
        # intrinsic term dominates can get steadily worse at winning.
        self.best_name = best_name
        # Selection is on mean margin, not win rate: over ~60 evaluations a
        # 50-game win rate (SE ~0.07) would mostly pick the luckiest checkpoint.
        # The reported number still comes from the 300-game harness on disjoint
        # seeds, so this choice cannot inflate what gets published.
        #
        # Restored from the curve, not reset to -inf, so the first evaluation
        # after a resume replaces *_best only if it beats the best so far.
        self.best_margin = max(
            (float(r["mean_margin"]) for r in self.history), default=-float("inf")
        )
        # Convergence stopping on the trailing slope (see convergence.py).
        self.convergence = ConvergenceDetector(args.patience, args.window,
                                               args.min_slope)
        self.convergence.seed((float(r["env_steps"]), float(r["mean_margin"]))
                              for r in self.history)
        self.converged_at = 0
        self._stop = False

    def _load_existing(self, phase: str) -> list[dict]:
        """Rows already recorded for this phase, so a resume appends."""
        import csv

        path = self.run_dir / "eval_history.csv"
        if not path.exists():
            return []
        with path.open(newline="", encoding="utf-8") as handle:
            return [dict(r) for r in csv.DictReader(handle) if r.get("phase") == phase]

    def build(self):
        outer = self

        class _Callback(outer._base):
            def _on_step(self) -> bool:
                if self.num_timesteps * outer.steps_per_call < outer._next:
                    return True
                outer._next += outer.args.eval_freq
                outer.record(self.model, self.num_timesteps * outer.steps_per_call)
                if outer._stop:
                    outer.converged_at = int(outer.offset
                                             + self.num_timesteps * outer.steps_per_call)
                    print(f"    CONVERGED: {outer.convergence.reason()}. Stopping "
                          f"phase {outer.phase} at {outer.converged_at:,} env steps.",
                          flush=True)
                    outer.write_converged()
                    return False
                return True

        return _Callback()

    def record(self, model, env_steps: int) -> None:
        from seven_wonders_eval import evaluate_policy
        from seven_wonders_hrl.goal_log import entropy_nats
        from seven_wonders_hrl.policies import finished_logs

        policy = self.policy_factory(model)
        records = evaluate_policy(
            policy, games=self.args.eval_episodes,
            base_seed=self.args.eval_base_seed + 250_000,
            player_count=self.args.players, wonder_mode=self.args.wonders,
        )
        win = sum(r.won for r in records) / len(records)
        margin = float(np.mean([r.margin for r in records]))
        # Goal entropy tracked during training, not only after it: the collapse
        # detector of thesis Section 4.4 is far more useful as a live signal.
        # Only meaningful where a manager chooses: in phase A the goals are
        # drawn uniformly, so their entropy says nothing about the agent.
        logs = finished_logs(policy) if self.phase != "A" else []
        entropy = entropy_nats([g for log in logs for g in log]) if logs else ""
        switches = float(np.mean([
            sum(1 for a, b in zip(log, log[1:]) if a != b) / max(len(log) - 1, 1)
            for log in logs
        ])) if logs else 0.0

        self.history.append({
            "env_steps": self.offset + env_steps, "phase": self.phase,
            "win_rate": round(win, 4), "mean_margin": round(margin, 3),
            "goal_entropy_nats": round(entropy, 4) if entropy != "" else "",
            "goal_switch_rate": round(switches, 4) if logs else "",
        })
        improved = ""
        if margin > self.best_margin:
            self.best_margin = margin
            if self.best_name is not None:
                model.save(self.run_dir / self.best_name)
                improved = "  <- best so far, saved"
        self._stop = self.convergence.update(self.offset + env_steps, margin)
        extra = f"  goal H {entropy:.2f} nats" if entropy != "" else ""
        print(f"    [eval @ {self.offset + env_steps:,} env steps] win {win:.3f}  "
              f"margin {margin:+.2f}{extra}{improved}", flush=True)
        self.flush()

    def write_converged(self) -> None:
        """Record where this phase converged, for the protocol appendix."""
        import json

        path = self.run_dir / "converged.json"
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        data[self.phase] = {"converged_at_env_steps": self.converged_at,
                            "patience_evals": self.args.patience,
                            "window": self.args.window,
                            "min_slope": self.args.min_slope,
                            "final_slope_vp_per_1M": round(self.convergence.slope, 3),
                            "eval_freq": self.args.eval_freq,
                            "best_margin": round(self.best_margin, 3)}
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def flush(self) -> None:
        import csv

        fields = ["env_steps", "phase", "win_rate", "mean_margin",
                  "goal_entropy_nats", "goal_switch_rate"]
        path = self.run_dir / "eval_history.csv"
        existing = []
        if path.exists():
            with path.open(newline="", encoding="utf-8") as handle:
                existing = [r for r in csv.DictReader(handle) if r.get("phase") != self.phase]
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(existing)
            writer.writerows(self.history)


PHASE_ORDER = ("A", "B", "C")


def spent_budget(run_dir: Path, before_phase: str | None = None) -> int:
    """Environment steps recorded in the ledger.

    ``before_phase`` sums only the phases that ran *earlier*. That is what the
    learning-curve offset needs: on a resume SB3's ``num_timesteps`` already
    carries this phase's own prior steps, so adding the ledger's entry for the
    same phase would count them twice and push the curve past the real budget.
    """
    path = run_dir / "phase_budget.json"
    if not path.exists():
        return 0
    ledger = json.loads(path.read_text(encoding="utf-8"))
    if before_phase is None:
        return int(ledger.get("total", 0))
    cutoff = PHASE_ORDER.index(before_phase)
    return int(sum(ledger.get(name, 0) for name in PHASE_ORDER[:cutoff]))


def preferred_model(run_dir: Path, best: str, final: str) -> Path:
    """The checkpoint to carry forward: the best evaluated one when it exists.

    Falls back to the final weights for runs too short to have produced an
    evaluation, so a smoke test still works.
    """
    best_path, final_path = run_dir / f"{best}.zip", run_dir / f"{final}.zip"
    if best_path.exists():
        return run_dir / best
    if final_path.exists():
        return run_dir / final
    raise SystemExit(f"no {best}.zip or {final}.zip in {run_dir}")


def capture_hrl_config(args, run_dir: Path, device: str, goals, phase: str) -> dict:
    """Record what this phase actually was, so runs stay tellable apart later.

    The flat baseline records the same; without it two HRL runs that differ
    only in `--alpha` or `--no-normalize` are indistinguishable from their
    artifacts, which makes the ablations unreadable after the fact.
    """
    import platform
    import subprocess
    import sys
    from datetime import datetime, timezone
    from importlib.metadata import PackageNotFoundError, version

    def run(*cmd: str) -> str | None:
        try:
            return subprocess.check_output(cmd, cwd=Path(__file__).parent,
                                           stderr=subprocess.DEVNULL, text=True).strip()
        except Exception:
            return None

    def pkg(name: str) -> str | None:
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    path = run_dir / "run_config.json"
    config = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if phase in config:
        # A resumed session must not erase the record of the first one; the
        # original arguments are what the earlier steps were trained under.
        config.setdefault(f"{phase}_sessions", []).append(config[phase])
    config[phase] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": args.seed,
        "timesteps": args.timesteps,
        "alpha": args.alpha,
        "normalize_reward": not args.no_normalize,
        "extrinsic_reward": "shaped",
        "k": args.k,
        "goals": [g.name for g in goals],
        "n_envs": args.n_envs,
        "vec_env": args.vec_env,
        "torch_threads": args.torch_threads,
        "players": args.players,
        "wonders": args.wonders,
        "device": device,
        # Protocol flags: a convergence claim is only meaningful under a
        # constant rate, so which schedule ran is part of the record.
        "lr_schedule": args.lr,
        "manager_ent_coef": args.manager_ent_coef,
        "convergence": {"patience": args.patience, "window": args.window,
                        "min_slope": args.min_slope},
        "code_version": {"commit": run("git", "rev-parse", "HEAD"),
                         "dirty": bool(run("git", "status", "--porcelain"))},
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                        "torch": pkg("torch"), "sb3_contrib": pkg("sb3_contrib")},
    }
    path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return config


def guard_existing(run_dir: Path, artifact: str, phase: str, force: bool) -> None:
    """Refuse to overwrite a trained model, as train_ppo.py does for run dirs."""
    if (run_dir / f"{artifact}.zip").exists() and not force:
        raise SystemExit("\n".join([
            f"{run_dir / (artifact + '.zip')} already exists.",
            f"Phase {phase} would overwrite it, and the run it belongs to would be lost.",
            "Use a fresh --run-dir (one per ablation arm is the intended layout),",
            "or pass --force to overwrite deliberately.",
        ]))


# --------------------------------------------------------------------------- #
# Phase A - goal-conditioned worker                                            #
# --------------------------------------------------------------------------- #

def latest_worker_checkpoint(run_dir: Path) -> tuple[Path | None, int]:
    """Newest ``worker_<N>_steps.zip`` and its step count, or (None, 0)."""
    found: list[tuple[int, Path]] = []
    for path in (run_dir / "checkpoints_worker").glob("worker_*_steps.zip"):
        try:
            found.append((int(path.stem.split("_")[-2]), path))
        except (IndexError, ValueError):
            continue
    if not found:
        return None, 0
    steps, path = max(found)
    return path, steps


def latest_manager_checkpoint(run_dir: Path) -> tuple[Path | None, int]:
    """Newest ``manager_<N>_steps.zip`` and its step count, or (None, 0).

    The count is in *manager decisions*, not environment steps: that is what
    SB3 restores into ``num_timesteps``, and phase B multiplies by K only when
    reporting.
    """
    found: list[tuple[int, Path]] = []
    for path in (run_dir / "checkpoints_manager").glob("manager_*_steps.zip"):
        try:
            found.append((int(path.stem.split("_")[-2]), path))
        except (IndexError, ValueError):
            continue
    if not found:
        return None, 0
    steps, path = max(found)
    return path, steps


def phase_a(args, run_dir: Path, device: str, goals) -> None:
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.callbacks import CheckpointCallback

    checkpoint, resumed = (None, 0)
    if args.resume:
        checkpoint, resumed = latest_worker_checkpoint(run_dir)
        print(f"  resume     : {checkpoint.name if checkpoint else 'nothing found'}"
              + (f" at {resumed:,} steps" if resumed else ""))
    if checkpoint is None:
        # Nothing to continue from, so this is a fresh run whatever the flag
        # says: apply the same guard, or --resume on a typo'd path would
        # silently overwrite a finished worker.
        guard_existing(run_dir, "worker", "A", args.force)
    capture_hrl_config(args, run_dir, device, goals, "A")

    vec = make_vec_env([
        worker_env_thunk(args.seed * 1000 + i, args.alpha, args.k, goals,
                         args.players, args.wonders, not args.no_normalize)
        for i in range(args.n_envs)
    ], args.vec_env)
    if checkpoint is not None:
        # Restores weights, optimiser state and the LR-schedule position.
        model = MaskablePPO.load(checkpoint, env=vec, device=device,
                                 tensorboard_log=str(run_dir / "tensorboard"))
    else:
        model = MaskablePPO(
            "MultiInputPolicy", vec, seed=args.seed,
            learning_rate=lr_for(args),
            n_steps=256, batch_size=256, n_epochs=8, gamma=1.0, gae_lambda=0.95,
            clip_range=0.2, ent_coef=0.02, vf_coef=0.5, max_grad_norm=0.5,
            policy_kwargs={"net_arch": {"pi": [512, 256], "vf": [512, 256]}},
            tensorboard_log=str(run_dir / "tensorboard"), device=device, verbose=1,
        )
    def reference_policy(model):
        # The worker is scored under one goal drawn uniformly per episode, one
        # of the two goal processes it trains under. The age schedule is not
        # used here: it opens with ECO, under which the worker mostly discards
        # in age I, so its score would hide the worker's progress. It remains a
        # comparator for the learned manager in the evaluation.
        return ScriptedManagerPolicy(WorkerPolicy(model, goals=goals),
                                     EpisodeUniform(goals), k=args.k)

    curve = HRLEvalCallback(run_dir, args, goals, "A", reference_policy,
                            offset=spent_budget(run_dir, before_phase="A"),
                            best_name="worker_best")
    started = time.perf_counter()
    remaining = max(args.timesteps - resumed, 0)
    if remaining == 0:
        raise SystemExit(f"already at {resumed:,} of {args.timesteps:,} steps; raise --timesteps")
    model.learn(
        total_timesteps=remaining,
        reset_num_timesteps=resumed == 0,
        callback=[
            CheckpointCallback(save_freq=max(args.checkpoint_freq // args.n_envs, 1),
                               save_path=str(run_dir / "checkpoints_worker"),
                               name_prefix="worker"),
            curve.build(),
        ],
        progress_bar=not args.no_progress_bar,
    )
    model.save(run_dir / "worker")
    elapsed = time.perf_counter() - started
    # SB3 rounds a request up to a whole rollout (n_steps x n_envs), so the
    # consumed count is what the step ledger (thesis Table 6.5) needs.
    actual = int(model.num_timesteps)
    print(f"phase A: at {actual:,} steps ({actual - resumed:,} this session, "
          f"{(actual - resumed) / elapsed:.0f} steps/s)")
    # Absolute: num_timesteps already counts everything phase A has ever done,
    # including sessions that were interrupted before they could record.
    record_budget(run_dir, "A", actual, absolute=True)


# --------------------------------------------------------------------------- #
# Phase B - manager over a frozen worker                                       #
# --------------------------------------------------------------------------- #

def phase_b(args, run_dir: Path, device: str, goals) -> None:
    checkpoint, resumed = (None, 0)
    if args.resume:
        checkpoint, resumed = latest_manager_checkpoint(run_dir)
        print(f"  resume     : {checkpoint.name if checkpoint else 'nothing found'}"
              + (f" at {resumed:,} manager decisions" if resumed else ""))
    if checkpoint is None:
        # Nothing to continue from, so this is a fresh run whatever the flag
        # says - apply the guard, or --resume on a typo'd path would silently
        # overwrite a finished manager.
        guard_existing(run_dir, "manager", "B", args.force)
    capture_hrl_config(args, run_dir, device, goals, "B")
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback

    # Deterministic at BOTH manager training and evaluation. A stochastic
    # worker would optimise the manager against transition dynamics it never
    # meets at test time, and the flat baseline is evaluated deterministically
    # too.
    worker = WorkerPolicy.load(preferred_model(run_dir, "worker_best", "worker"),
                               goals=goals, deterministic=True,
                               device=env_side_device(args, device))
    vec = make_vec_env([
        manager_env_thunk(worker, args.seed * 1000 + i, args.k, goals,
                          args.players, args.wonders)
        for i in range(args.n_envs)
    ], args.vec_env)
    # Episodes are 3 decisions long, so a 256-step rollout still holds ~85 of
    # them. The entropy coefficient is raised because collapse onto one goal is
    # the manager's dominant failure mode (thesis Section 4.4).
    if checkpoint is not None:
        # Restores weights, optimiser state and the LR-schedule position.
        model = PPO.load(checkpoint, env=vec, device=device,
                         tensorboard_log=str(run_dir / "tensorboard"))
    else:
        model = PPO(
            "MlpPolicy", vec, seed=args.seed,
            learning_rate=lr_for(args),
            n_steps=256, batch_size=256, n_epochs=8, gamma=1.0, gae_lambda=0.95,
            clip_range=0.2, ent_coef=args.manager_ent_coef, vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs={"net_arch": {"pi": [256, 128], "vf": [256, 128]},
                           "activation_fn": __import__("torch").nn.Tanh},
            tensorboard_log=str(run_dir / "tensorboard"), device=device, verbose=1,
        )
    # The manager's step is K engine rounds, so its budget is counted in
    # environment decisions, not in manager decisions.
    manager_steps = max(1, args.timesteps // args.k)

    def learned_policy(manager_model):
        return HierarchicalPolicy(manager_model, WorkerPolicy(worker.model, goals=goals),
                                  k=args.k, goals=goals)

    curve = HRLEvalCallback(run_dir, args, goals, "B", learned_policy,
                            offset=spent_budget(run_dir, before_phase="B"),
                            steps_per_call=args.k, best_name="manager_best")
    started = time.perf_counter()
    remaining = max(manager_steps - resumed, 0)
    if remaining == 0:
        raise SystemExit(f"already at {resumed:,} of {manager_steps:,} manager "
                         "decisions; raise --timesteps")
    model.learn(
        total_timesteps=remaining,
        reset_num_timesteps=resumed == 0,
        callback=[
            CheckpointCallback(save_freq=max(manager_steps // 8, 1),
                               save_path=str(run_dir / "checkpoints_manager"),
                               name_prefix="manager"),
            curve.build(),
        ],
        progress_bar=not args.no_progress_bar,
    )
    model.save(run_dir / "manager")
    elapsed = time.perf_counter() - started
    actual_manager = int(model.num_timesteps)
    actual_env = actual_manager * args.k
    print(f"phase B: {actual_manager:,} manager decisions "
          f"({actual_env:,} env steps) in {elapsed:.0f}s")
    # Absolute, not a delta: an interrupted session never reaches this call, so
    # adding only the resumed session's steps would under-report the budget.
    record_budget(run_dir, "B", actual_env, absolute=True)


# --------------------------------------------------------------------------- #
# Phase C - alternating fine-tuning                                            #
# --------------------------------------------------------------------------- #

def _set_learning_rate(model, schedule) -> None:
    """Change a live model's learning rate.

    Assigning ``model.learning_rate`` alone does nothing: SB3 reads
    ``model.lr_schedule``, which is built once in ``_setup_model``. Without the
    rebuild the phase C x0.3 reduction silently never happens.
    """
    model.learning_rate = schedule
    model._setup_lr_schedule()


def _quick_win_rate(manager, worker_model, args, goals, games: int) -> float:
    """Short harness evaluation used only for the phase C stability check."""
    from seven_wonders_eval import evaluate_policy

    policy = HierarchicalPolicy(manager, WorkerPolicy(worker_model, goals=goals),
                                k=args.k, goals=goals)
    records = evaluate_policy(policy, games=games, base_seed=args.eval_base_seed + 500_000,
                              player_count=args.players, wonder_mode=args.wonders)
    return sum(r.won for r in records) / len(records)


STABILITY_DROP = 0.05


def is_stability_drop(baseline_win: float, win: float) -> bool:
    """True when ``win`` is more than five points below the phase-B reference.

    Both rates are fractions of the same number of games, so a drop of exactly
    five points must not count. A small tolerance keeps floating-point rounding
    from turning such a drop into one slightly above 0.05.
    """
    return baseline_win - win > STABILITY_DROP + 1e-9


def load_phase_c_state(run_dir: Path) -> dict | None:
    """Rolling phase-C state, written after every block so C is resumable.

    The rolling models and this state let an interrupted phase C continue
    instead of redoing its completed blocks. The ``*_preC`` stability fallback
    is written once, at the start, and never overwritten, so a resumed run can
    still revert to the phase-B agent (thesis Section 4.5).
    """
    path = run_dir / "phase_c_state.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def phase_c(args, run_dir: Path, device: str, goals) -> None:
    state = load_phase_c_state(run_dir)
    if state is not None and not args.resume and not args.force:
        raise SystemExit("\n".join([
            f"{run_dir} holds an interrupted phase C "
            f"({state['completed_blocks']} blocks done).",
            "Pass --resume to continue it, or --force to start phase C over "
            "(which discards those blocks).",
        ]))
    if not args.resume:
        state = None
    capture_hrl_config(args, run_dir, device, goals, "C")
    from sb3_contrib import MaskablePPO
    from stable_baselines3 import PPO

    from seven_wonders_hrl.schedules import ManagerSchedule

    block = args.block
    blocks = max(1, args.timesteps // block)
    if state is not None:
        # Continue from the rolling per-block saves, not from the phase-B
        # models, or the completed blocks would be silently redone.
        manager = PPO.load(run_dir / "manager_c", device=device)
        worker_model = MaskablePPO.load(run_dir / "worker_c", device=device)
        print(f"  resume     : phase C at block {state['completed_blocks']}/{blocks}")
    else:
        manager = PPO.load(preferred_model(run_dir, "manager_best", "manager"),
                           device=device)
        worker_model = MaskablePPO.load(preferred_model(run_dir, "worker_best", "worker"),
                                        device=device)

    # Checkpointed before C so an unstable run can fall back to the phase-B
    # agent (thesis Section 4.5). Written once and never overwritten: on a resume
    # the models in memory are already fine-tuned, so re-saving them here would
    # replace the fallback with the very thing it exists to fall back from.
    if not (run_dir / "worker_preC.zip").exists():
        worker_model.save(run_dir / "worker_preC")
    if not (run_dir / "manager_preC.zip").exists():
        manager.save(run_dir / "manager_preC")

    curve = HRLEvalCallback(run_dir, args, goals, "C", lambda m: None,
                            offset=spent_budget(run_dir, before_phase="C"))
    if state is not None:
        # The stability test compares against the phase-B agent, so its
        # reference must be the one measured before any fine-tuning happened.
        baseline_win = state["baseline_win"]
        history = state["history"]
        consecutive_drops = state["consecutive_drops"]
        completed_blocks = state["completed_blocks"]
        print(f"  phase B reference win rate: {baseline_win:.3f} (restored)")
    else:
        baseline_win = _quick_win_rate(manager, worker_model, args, goals,
                                       args.stability_games)
        print(f"  phase B reference win rate: {baseline_win:.3f}")
        history = [baseline_win]
        consecutive_drops = 0
        completed_blocks = 0

    def save_phase_c_state() -> None:
        worker_model.save(run_dir / "worker_c")
        manager.save(run_dir / "manager_c")
        (run_dir / "phase_c_state.json").write_text(
            json.dumps({"history": history, "baseline_win": baseline_win,
                        "consecutive_drops": consecutive_drops,
                        "completed_blocks": completed_blocks,
                        "block": block}, indent=2), encoding="utf-8")
        record_budget(run_dir, "C", completed_blocks * block, absolute=True)

    for index in range(completed_blocks, blocks):
        training_worker = index % 2 == 0
        if training_worker:
            # Worker block: goals now come on-policy from the manager, which
            # corrects phase A's scripted goal distribution.
            # The manager is embedded in the env here, so under subproc it must
            # be the CPU mirror, refreshed from the weights this block starts
            # with rather than reused across blocks.
            env_manager = (cpu_mirror(manager)
                           if env_side_device(args, device) != device else manager)

            def make_env(i: int):
                def thunk() -> GoalConditionedEnv:
                    return GoalConditionedEnv(
                        schedule=ManagerSchedule(env_manager, k=args.k, goals=goals),
                        alpha=args.alpha, normalize_reward=not args.no_normalize,
                        k=args.k, goals=goals,
                        player_count=args.players, wonder_mode=args.wonders,
                        seed=args.seed * 1000 + i + index * 97,
                    )

                return thunk

            swap_env(worker_model,
                     make_vec_env([make_env(i) for i in range(args.n_envs)],
                                  args.vec_env))
            _set_learning_rate(worker_model, lr_for(args, 9e-5, 9e-6))  # x0.3
            worker_model.learn(total_timesteps=block, reset_num_timesteps=False,
                               progress_bar=not args.no_progress_bar)
        else:
            env_worker_model = (cpu_mirror(worker_model)
                                if env_side_device(args, device) != device
                                else worker_model)
            worker = WorkerPolicy(env_worker_model, goals=goals, deterministic=True)
            swap_env(manager, make_vec_env([
                manager_env_thunk(worker, args.seed * 1000 + i + index * 97, args.k,
                                  goals, args.players, args.wonders)
                for i in range(args.n_envs)
            ], args.vec_env))
            _set_learning_rate(manager, lr_for(args, 9e-5, 9e-6))
            manager.learn(total_timesteps=max(1, block // args.k),
                          reset_num_timesteps=False,
                          progress_bar=not args.no_progress_bar)

        completed_blocks += 1
        win = _quick_win_rate(manager, worker_model, args, goals, args.stability_games)
        history.append(win)
        # Same curve file as A and B, so the learning curve has one x-axis.
        curve.history.append({
            "env_steps": curve.offset + (index + 1) * block, "phase": "C",
            "win_rate": round(win, 4), "mean_margin": 0.0,
            "goal_entropy_nats": 0.0, "goal_switch_rate": 0.0,
        })
        curve.flush()
        drop = baseline_win - win
        consecutive_drops = consecutive_drops + 1 if is_stability_drop(baseline_win, win) else 0
        save_phase_c_state()
        print(f"  block {index + 1}/{blocks} ({'worker' if training_worker else 'manager'})"
              f"  win {win:.3f}  (vs phase B {baseline_win:+.3f} -> {-drop:+.3f})")

        if consecutive_drops >= 2:
            # A drop of more than five points twice running means the
            # non-stationarity is winning; keep the phase-B agent and say so.
            print("  UNSTABLE: win rate fell >5 points twice running - "
                  "reverting to the phase-B checkpoint and stopping phase C.")
            worker_model = MaskablePPO.load(run_dir / "worker_preC", device=device)
            manager = PPO.load(run_dir / "manager_preC", device=device)
            (run_dir / "phase_c_reverted.json").write_text(
                json.dumps({"history": history, "reverted": True,
                            "baseline_win": baseline_win}, indent=2), encoding="utf-8")
            break

    worker_model.save(run_dir / "worker")
    manager.save(run_dir / "manager")
    (run_dir / "phase_c_history.json").write_text(
        json.dumps({"history": history, "baseline_win": baseline_win,
                    "reverted": consecutive_drops >= 2}, indent=2), encoding="utf-8")
    # Only the blocks that actually ran: phase C can stop early on instability.
    record_budget(run_dir, "C", completed_blocks * block, absolute=True)
    # Phase C is finished, so the rolling resume state must not linger - it
    # would make the next invocation think an interrupted run needs continuing.
    (run_dir / "phase_c_state.json").unlink(missing_ok=True)


# --------------------------------------------------------------------------- #
# Evaluation of every arm                                                      #
# --------------------------------------------------------------------------- #

def phase_eval(args, run_dir: Path, device: str, goals) -> None:
    from seven_wonders_eval.report import records_to_csv, summary_to_csv
    from seven_wonders_hrl.goal_log import format_report as format_goal_report
    from seven_wonders_hrl.goal_log import usage_stats, write_goal_log
    from seven_wonders_hrl.policies import finished_logs
    from seven_wonders_hrl.schedules import Fixed, SegmentUniform

    worker = WorkerPolicy.load(preferred_model(run_dir, "worker_best", "worker"),
                               goals=goals, device=device)
    arms: dict[str, object] = {}
    for goal in goals:
        arms[f"scripted-fixed:{goal.name}"] = ScriptedManagerPolicy(
            worker, Fixed(goal), k=args.k, name=f"hrl-fixed-{goal.name}")
    arms["scripted-age"] = ScriptedManagerPolicy(
        worker, AgeSchedule(args.k), k=args.k, name="hrl-age")
    arms["scripted-uniform"] = ScriptedManagerPolicy(
        worker, SegmentUniform(args.k, goals), k=args.k, name="hrl-uniform")
    if (run_dir / "manager.zip").exists() or (run_dir / "manager_best.zip").exists():
        arms["learned-manager"] = HierarchicalPolicy.load(
            preferred_model(run_dir, "manager_best", "manager"), worker,
            k=args.k, goals=goals)

    out = run_dir / "arms"
    out.mkdir(parents=True, exist_ok=True)
    rows, usage_reports = [], []
    for index, (name, policy) in enumerate(arms.items(), start=1):
        print(f"  [{index}/{len(arms)}] {name} - {args.eval_games} games…", flush=True)
        records, summaries = evaluate_arm(policy, args.eval_games, args.eval_base_seed,
                                          args.players, args.wonders, args.agent_seat)
        records_to_csv(records, out / f"{name.replace(':', '_')}_games.csv")
        summary_to_csv(list(summaries.values()), out / f"{name.replace(':', '_')}_summary.csv", name)
        win = summaries["win_rate"]
        rows.append((name, win.mean, win.ci_low, win.ci_high,
                     summaries["mean_margin"].mean))

        # Goal usage is only meaningful where a manager actually chose.
        logs = finished_logs(policy)
        if logs:
            slug = name.replace(":", "_")
            write_goal_log(logs, out / f"{slug}_goal_log.csv")
            stats = usage_stats(logs)
            usage_reports.append(format_goal_report(stats, label=name))
            # Only a learned manager can "collapse": a scripted-fixed arm has
            # zero entropy by construction, which is the arm, not a failure.
            if stats["collapsed"] and "learned" in name:
                print(f"      goal entropy {stats['entropy_nats']:.3f} nats "
                      f"- COLLAPSED (below 0.5 nats)")
        print(f"  {name:<26} win {win.mean:.3f} [{win.ci_low:.3f}, {win.ci_high:.3f}]"
              f"   margin {summaries['mean_margin'].mean:+.2f}")

    lines = ["| Arm | Win rate [95% CI] | Mean margin |", "| --- | --- | --: |"]
    for name, mean, low, high, margin in sorted(rows, key=lambda r: -r[1]):
        lines.append(f"| `{name}` | {mean:.3f} [{low:.3f}, {high:.3f}] | {margin:+.2f} |")
    (run_dir / "arms_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwritten: {run_dir / 'arms_summary.md'}")


def phase_gate(args, run_dir: Path, device: str, goals) -> None:
    """Run the phase-A falsification test and write its report."""
    from seven_wonders_eval.policies import SB3ModelPolicy
    from seven_wonders_hrl import gate as gate_module

    worker = WorkerPolicy.load(preferred_model(run_dir, "worker_best", "worker"),
                               goals=goals, device=device)

    # The null needs two independently seeded flat baselines measured the same
    # way; without them separation has no noise floor to beat.
    flat = []
    for path in args.flat_models:
        model = SB3ModelPolicy.from_zip(path)
        flat.append(lambda game, seat, m=model: m.select_action(game, seat))
    if len(flat) < 2:
        print("  WARNING: fewer than two flat baselines given - separation "
              "will be reported uncalibrated (the gate needs the null).")

    verdict = gate_module.run_gate(
        worker, games=args.gate_games, base_seed=args.eval_base_seed,
        players=args.players, wonders=args.wonders, flat_models=flat,
    )
    gate_module.save(verdict, run_dir)
    print(gate_module.format_report(verdict))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the hierarchical agent.")
    parser.add_argument("--phase", choices=("A", "B", "C", "gate", "eval"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timesteps", type=int, default=None,
                        help="default: 10M for phases A and B (a cap), 2M for phase C")
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--alpha", type=float, default=0.5, help="intrinsic weight")
    parser.add_argument("--no-normalize", action="store_true",
                        help="mix the raw reward terms without normalisation (fails gate G-A)")
    parser.add_argument("--k", type=int, default=DEFAULT_K, help="manager interval")
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--players", type=int, default=3)
    parser.add_argument("--agent-seat", type=int, default=0,
                        help="seat the agent occupies; the robustness slice "
                             "moves it off 0, as the flat harness can")
    parser.add_argument("--wonders", choices=("random", "day", "night"), default="random")
    parser.add_argument("--checkpoint-freq", type=int, default=25_000)
    parser.add_argument("--block", type=int, default=25_000, help="phase C block size")
    parser.add_argument("--stability-games", type=int, default=60,
                        help="games per phase C stability check")
    parser.add_argument("--eval-games", type=int, default=300)
    parser.add_argument("--eval-freq", type=int, default=20_000,
                        help="env steps between learning-curve points")
    parser.add_argument("--eval-episodes", type=int, default=50,
                        help="games per learning-curve point")
    parser.add_argument("--manager-ent-coef", type=float, default=0.05,
                        help="manager entropy coefficient; raising it is the "
                             "pre-specified remedy when goal entropy collapses "
                             "below 0.5 nats (thesis Section 6.10.1)")
    parser.add_argument("--gate-games", type=int, default=200,
                        help="games per goal for gate G-A")
    parser.add_argument("--flat-models", nargs="*", default=[
                            "runs/flat_conv_seed0/final_model.zip",
                            "runs/flat_conv_seed1/final_model.zip"],
                        help="two flat baselines supplying the separation null")
    parser.add_argument("--eval-base-seed", type=int, default=1_000_000)
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--patience", type=int, default=None,
                        help="stop the phase after N consecutive trailing windows that "
                             "rule out further improvement; 0 disables. Default: 3 "
                             "for phases A and B, 0 for phase C")
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW,
                        help="evaluations in the trailing convergence regression")
    parser.add_argument("--min-slope", type=float, default=DEFAULT_MIN_SLOPE,
                        help="improvement rate (VP of margin per 1M steps) below "
                             "which the phase counts as converged")
    parser.add_argument("--lr", choices=("linear", "constant"), default="constant",
                        help="constant is required for run-to-convergence")
    parser.add_argument("--vec-env", choices=("dummy", "subproc"), default="dummy",
                        help="subproc gives each environment its own process "
                             "(POSIX only); identical hyperparameters, parallel "
                             "rollout collection")
    parser.add_argument("--torch-threads", type=int, default=1,
                        help="torch intra-op threads; 1 avoids oversubscribing the "
                             "cores the environment workers need")
    parser.add_argument("--no-progress-bar", action="store_true")
    parser.add_argument("--resume", action="store_true",
                        help="continue an interrupted phase A, B or C from its "
                             "newest checkpoint")
    parser.add_argument("--force", action="store_true",
                        help="overwrite an existing worker/manager in the run dir")
    args = parser.parse_args()

    goals = GOALS
    if args.timesteps is None:
        args.timesteps = PHASE_STEPS.get(args.phase, 0)
    if args.patience is None:
        # Phase C is a fixed-length stage and is not tested for convergence.
        args.patience = 0 if args.phase == "C" else DEFAULT_PATIENCE
    run_dir = Path(args.run_dir or f"runs/hrl_seed{args.seed}")
    run_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)

    print("=" * 64)
    print(f"Seven Wonders - hierarchical, phase {args.phase}")
    print(f"  device     : {describe_device(device)}")
    print(f"  run dir    : {run_dir}")
    # `--seed` and `--timesteps` only mean something while training. The gate
    # and eval phases read whichever worker the run dir holds, so printing a
    # seed there suggests they all ran on seed 0 when they did not.
    if args.phase in ("A", "B", "C"):
        print(f"  goals      : {[g.name for g in goals]}  (K={args.k}, alpha={args.alpha}, "
              f"normalise={not args.no_normalize})")
        print(f"  budget     : {args.timesteps:,} env steps   seed {args.seed}")
        print(f"  vectorise  : {args.vec_env}  "
              f"({limit_torch_threads(args.torch_threads)} torch thread(s))")
    else:
        spent = spent_budget(run_dir)
        print(f"  evaluating : the worker trained in this run dir "
              f"({spent:,} env steps spent)")
    print("=" * 64)

    if args.phase == "A":
        phase_a(args, run_dir, device, goals)
    elif args.phase == "B":
        phase_b(args, run_dir, device, goals)
    elif args.phase == "C":
        phase_c(args, run_dir, device, goals)
    elif args.phase == "gate":
        phase_gate(args, run_dir, device, goals)
    else:
        phase_eval(args, run_dir, device, goals)

    ledger_path = run_dir / "phase_budget.json"
    if ledger_path.exists():
        print(f"\nbudget ledger: {json.loads(ledger_path.read_text(encoding='utf-8'))}")


if __name__ == "__main__":
    main()

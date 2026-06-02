"""Train the Go2 velocity-tracking walker with PPO in mjx + JAX.

Output: a checkpoint directory matching the contract documented in
``envs/expert_policies._LoadedWalker``:

    <out_dir>/walker.json    metadata
    <out_dir>/walker.npz     params (numpy), plus obs normalizer stats
    <out_dir>/training_log.csv

The forward-pass binding for the loaded walker (used by ``Go2Expert.act``) is
implemented at the bottom of ``envs/expert_policies.py`` so that demo collection
runs without a JAX dependency on its hot path.

Run via:
    uv run python item01_crossmorph/scripts/train_go2_walker.py \\
            --total-steps 30000000 --num-envs 4096 --out results/item01/go2_walker
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any

import flax.linen as nn
import flax.struct
import jax
import jax.numpy as jnp
import numpy as np
import optax

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from envs.go2_walker_env import (  # noqa: E402
    Go2WalkerEnv, WalkerState, OBS_DIM, N_ACTIONS, RobotConfig, GO2_CONFIG, ROBOTS,
)
from envs.mjx_locomote_env import LocomoteToTargetEnv  # noqa: E402


# =============================================================
# Network
# =============================================================

class ActorCritic(nn.Module):
    """Tanh-MLP shared trunk, separate actor head (mean) and critic head (V).

    State-independent log-std (learnable global parameter), per common locomotion
    PPO recipes. Activation: tanh (matches brax PPO baseline).

    Hidden (256, 256): matches v3 settings that gave the best mjx→mujoco transfer.
    Bigger networks (512, 256) caused the policy to over-fit mjx-specific physics
    and fail in the regular mujoco env at demo collection time.
    """
    hidden: tuple[int, ...] = (256, 256)
    action_dim: int = N_ACTIONS

    @nn.compact
    def __call__(self, obs: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        # Shared trunk.
        x = obs
        for h in self.hidden:
            x = nn.tanh(nn.Dense(h, kernel_init=nn.initializers.orthogonal(jnp.sqrt(2)))(x))
        # Actor head: action mean.
        mean = nn.Dense(self.action_dim,
                        kernel_init=nn.initializers.orthogonal(0.01))(x)
        # Critic head: scalar value.
        v = nn.Dense(1, kernel_init=nn.initializers.orthogonal(1.0))(x).squeeze(-1)
        # Global log_std (one per action dim).
        # Wider initial exploration than the standard PPO default; walking is
        # discovered via aggressive random action excursions.
        log_std = self.param("log_std", nn.initializers.constant(-0.1),
                             (self.action_dim,))
        return mean, log_std, v


# =============================================================
# Running mean/std for obs normalization
# =============================================================

@flax.struct.dataclass
class ObsStats:
    mean: jax.Array
    m2: jax.Array
    count: jax.Array

def _init_stats(dim: int) -> ObsStats:
    return ObsStats(
        mean=jnp.zeros((dim,), dtype=jnp.float32),
        m2=jnp.ones((dim,), dtype=jnp.float32),
        count=jnp.float32(1e-2),
    )

@jax.jit
def _update_stats(stats: ObsStats, batch: jax.Array) -> ObsStats:
    n = batch.shape[0]
    n = jnp.float32(n)
    batch_mean = jnp.mean(batch, axis=0)
    batch_var = jnp.var(batch, axis=0)
    delta = batch_mean - stats.mean
    new_count = stats.count + n
    new_mean = stats.mean + delta * (n / new_count)
    # Welford-style variance update.
    m_a = stats.m2 * stats.count
    m_b = batch_var * n
    new_m2 = (m_a + m_b + (delta ** 2) * stats.count * n / new_count) / new_count
    return ObsStats(mean=new_mean, m2=new_m2, count=new_count)

def _normalize(obs: jax.Array, stats: ObsStats) -> jax.Array:
    return (obs - stats.mean) / jnp.sqrt(jnp.maximum(stats.m2, 1e-4))


# =============================================================
# Rollout
# =============================================================

@dataclass
class RolloutBatch:
    obs: jax.Array        # (T, B, obs_dim)
    actions: jax.Array    # (T, B, act_dim)
    logp: jax.Array       # (T, B)
    rewards: jax.Array    # (T, B)
    dones: jax.Array      # (T, B)
    values: jax.Array     # (T, B)
    last_value: jax.Array # (B,)


def make_batched_env_fns(env: Go2WalkerEnv):
    @jax.jit
    def reset_batch(keys):
        return jax.vmap(env.reset)(keys)
    @jax.jit
    def step_batch(state, actions):
        return jax.vmap(env.step)(state, actions)
    return reset_batch, step_batch


def policy_step(params, stats, state, key, model_apply):
    obs_norm = _normalize(state.obs, stats)
    mean, log_std, value = jax.vmap(model_apply, in_axes=(None, 0))(params, obs_norm)
    std = jnp.exp(log_std)
    eps = jax.random.normal(key, mean.shape)
    action = mean + std * eps
    # log-prob of the Gaussian action.
    logp = -0.5 * (((action - mean) / std) ** 2 + 2.0 * log_std + jnp.log(2.0 * jnp.pi))
    logp = jnp.sum(logp, axis=-1)
    return action, logp, value


def compute_gae(rewards, dones, values, last_value, gamma: float, lam: float):
    """rewards, dones, values: (T, B). last_value: (B,). Returns adv, returns: (T, B)."""
    T = rewards.shape[0]
    adv = jnp.zeros_like(rewards)
    next_value = last_value
    next_adv = jnp.zeros_like(last_value)
    def _bwd(carry, x):
        nv, na = carry
        r, d, v = x
        nonterm = 1.0 - d
        delta = r + gamma * nv * nonterm - v
        a = delta + gamma * lam * nonterm * na
        return (v, a), a
    (_, _), adv_seq = jax.lax.scan(
        _bwd, (next_value, next_adv),
        (rewards, dones.astype(jnp.float32), values),
        reverse=True,
    )
    returns = adv_seq + values
    return adv_seq, returns


# =============================================================
# PPO update
# =============================================================

@dataclass
class PPOConfig:
    total_steps: int = 30_000_000
    num_envs: int = 4096
    unroll_length: int = 20
    num_minibatches: int = 32
    ppo_epochs: int = 4
    learning_rate: float = 3e-4
    clip_eps: float = 0.2
    gamma: float = 0.99
    gae_lambda: float = 0.95
    entropy_coef: float = 0.005
    value_coef: float = 0.5
    max_grad_norm: float = 1.0
    seed: int = 0


def make_train_step(model_apply, optimizer):
    def loss_fn(params, batch, advs, returns, clip_eps, ent_coef, val_coef):
        obs, actions, old_logp = batch
        mean, log_std, value = jax.vmap(model_apply, in_axes=(None, 0))(params, obs)
        std = jnp.exp(log_std)
        logp = -0.5 * (((actions - mean) / std) ** 2 + 2.0 * log_std + jnp.log(2.0 * jnp.pi))
        logp = jnp.sum(logp, axis=-1)
        ratio = jnp.exp(logp - old_logp)
        adv_norm = (advs - advs.mean()) / (advs.std() + 1e-8)
        clipped = jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
        pg_loss = -jnp.mean(jnp.minimum(ratio * adv_norm, clipped * adv_norm))
        v_loss = 0.5 * jnp.mean((returns - value) ** 2)
        entropy = jnp.mean(0.5 * (1.0 + jnp.log(2.0 * jnp.pi)) + log_std)
        loss = pg_loss + val_coef * v_loss - ent_coef * entropy
        approx_kl = jnp.mean(old_logp - logp)
        return loss, (pg_loss, v_loss, entropy, approx_kl)

    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)

    @jax.jit
    def step(params, opt_state, batch, advs, returns, clip_eps, ent_coef, val_coef):
        (loss, aux), grads = grad_fn(params, batch, advs, returns, clip_eps, ent_coef, val_coef)
        updates, new_opt_state = optimizer.update(grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)
        return new_params, new_opt_state, loss, aux
    return step


# =============================================================
# Training loop
# =============================================================

def run(cfg: PPOConfig, out_dir: Path, log_every: int = 1, save_every: int = 25,
        cmd_scale: float = 1.0, init_from: Path | None = None,
        robot: RobotConfig = GO2_CONFIG, domain_rand: bool = False,
        task: str = "walk") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if task == "locomote":
        # Train an end-to-end locomote-to-target policy directly on the mjx task
        # (reward = progress + reach bonus + upright − fall penalty). Same obs/action
        # dims (48/12) as the walker, so the network is unchanged.
        env = LocomoteToTargetEnv(robot=robot, random_push=domain_rand)
        print(f"task=locomote (target-reaching PPO) robot={robot.name}")
    else:
        env = Go2WalkerEnv(cmd_scale=cmd_scale, robot=robot, random_push=domain_rand)
    if domain_rand:
        print("domain randomization ON (random base pushes + obs noise)")
    reset_batch, step_batch = make_batched_env_fns(env)

    # Network.
    model = ActorCritic()
    rng = jax.random.PRNGKey(cfg.seed)
    rng, init_key = jax.random.split(rng)
    dummy_obs = jnp.zeros((OBS_DIM,), dtype=jnp.float32)
    params = model.init(init_key, dummy_obs)

    # Curriculum hand-off: optionally initialize params + obs stats from a
    # previous checkpoint. Used to chain a narrow-velocity → full-velocity
    # phase pair without restarting PPO from random init.
    init_obs_stats = None
    if init_from is not None:
        init_path = Path(init_from)
        npz = np.load(init_path / "walker.npz")
        flat = {k: jnp.asarray(npz[k]) for k in npz.files
                if k not in ("obs_mean", "obs_var", "obs_count")}
        nested: dict = {}
        for k, v in flat.items():
            parts = k.split("/")
            cur = nested
            for p in parts[:-1]:
                cur = cur.setdefault(p, {})
            cur[parts[-1]] = v
        params = nested
        if "obs_mean" in npz.files and "obs_var" in npz.files:
            saved_count = (float(npz["obs_count"])
                           if "obs_count" in npz.files else 1e6)
            init_obs_stats = (jnp.asarray(npz["obs_mean"]),
                              jnp.asarray(npz["obs_var"]),
                              saved_count)
        print(f"initialized params from {init_path}")
    print(f"cmd_scale={cmd_scale}")
    # Optimizer.
    schedule = optax.linear_schedule(
        init_value=cfg.learning_rate, end_value=cfg.learning_rate * 0.1,
        transition_steps=cfg.total_steps // (cfg.num_envs * cfg.unroll_length),
    )
    optimizer = optax.chain(
        optax.clip_by_global_norm(cfg.max_grad_norm),
        optax.adam(schedule),
    )
    opt_state = optimizer.init(params)

    # Wrap params in a list so we can mutate from outside the jit boundary.
    params_ref = [params]

    train_step = make_train_step(model.apply, optimizer)

    stats = _init_stats(OBS_DIM)
    if init_obs_stats is not None:
        # m2 in our ObsStats is the running variance (already divided by
        # count). Reuse saved (mean, m2, count) so Welford updates correctly
        # carry forward. Falls back to count=1e6 sentinel for legacy
        # checkpoints that didn't persist count.
        stats = ObsStats(
            mean=init_obs_stats[0].astype(jnp.float32),
            m2=init_obs_stats[1].astype(jnp.float32),
            count=jnp.float32(init_obs_stats[2]),
        )
    rng, k_envs = jax.random.split(rng)
    env_keys = jax.random.split(k_envs, cfg.num_envs)
    state = reset_batch(env_keys)
    if init_obs_stats is None:
        stats = _update_stats(stats, state.obs)

    log_rows: list[dict] = []
    steps_per_iter = cfg.num_envs * cfg.unroll_length
    n_iters = cfg.total_steps // steps_per_iter

    t0 = time.perf_counter()
    total_steps_done = 0
    iters = 0

    # Best-checkpoint tracking — quadruped PPO is notorious for policy collapse
    # after peak (catastrophic forgetting late in training). We persist the
    # highest-mean-reward checkpoint seen so far in addition to the final one.
    best_reward: float = -float("inf")
    best_iter: int = 0

    # We can't easily JIT a multi-step rollout that mutates `stats` (which is a JAX
    # pytree). Run the unroll step-by-step in Python; each step itself is JITted.
    while total_steps_done < cfg.total_steps:
        rollout_obs_list, rollout_act_list, rollout_logp_list = [], [], []
        rollout_r_list, rollout_d_list, rollout_v_list = [], [], []
        for t in range(cfg.unroll_length):
            rng, k = jax.random.split(rng)
            normed_obs = _normalize(state.obs, stats)
            action, logp, value = policy_step(params_ref[0], stats, state, k, model.apply)
            next_state = step_batch(state, action)
            # Per-env reset on done.
            rng, k_re = jax.random.split(rng)
            re_keys = jax.random.split(k_re, cfg.num_envs)
            new_init = reset_batch(re_keys)
            new_state = _conditional_reset(next_state, new_init)
            rollout_obs_list.append(normed_obs)
            rollout_act_list.append(action)
            rollout_logp_list.append(logp)
            rollout_r_list.append(next_state.reward)
            rollout_d_list.append(next_state.done.astype(jnp.float32))
            rollout_v_list.append(value)
            state = new_state
        # Stack to (T, B, ...).
        obs_buf = jnp.stack(rollout_obs_list)
        act_buf = jnp.stack(rollout_act_list)
        logp_buf = jnp.stack(rollout_logp_list)
        r_buf = jnp.stack(rollout_r_list)
        d_buf = jnp.stack(rollout_d_list)
        v_buf = jnp.stack(rollout_v_list)
        # Last value for bootstrap.
        _, _, last_value = policy_step(params_ref[0], stats, state, rng, model.apply)
        adv, ret = compute_gae(r_buf, d_buf, v_buf, last_value,
                               gamma=cfg.gamma, lam=cfg.gae_lambda)
        # Update obs stats from the rollout (helps normalize observations over time).
        stats = _update_stats(stats, obs_buf.reshape(-1, OBS_DIM))

        # Flatten for minibatching.
        T = cfg.unroll_length
        B = cfg.num_envs
        flat_obs = obs_buf.reshape(T * B, OBS_DIM)
        flat_act = act_buf.reshape(T * B, N_ACTIONS)
        flat_logp = logp_buf.reshape(T * B)
        flat_adv = adv.reshape(T * B)
        flat_ret = ret.reshape(T * B)

        mb_size = (T * B) // cfg.num_minibatches
        rng, k = jax.random.split(rng)
        perm_all = jax.random.permutation(k, T * B)

        pg_l = jnp.float32(0.0)
        v_l = jnp.float32(0.0)
        ent = jnp.float32(0.0)
        kl = jnp.float32(0.0)
        n_upd = 0
        for _ in range(cfg.ppo_epochs):
            for i in range(cfg.num_minibatches):
                idx = perm_all[i * mb_size:(i + 1) * mb_size]
                batch = (flat_obs[idx], flat_act[idx], flat_logp[idx])
                params_ref[0], opt_state, _, aux = train_step(
                    params_ref[0], opt_state, batch, flat_adv[idx], flat_ret[idx],
                    cfg.clip_eps, cfg.entropy_coef, cfg.value_coef,
                )
                pg_l += aux[0]; v_l += aux[1]; ent += aux[2]; kl += aux[3]
                n_upd += 1
        pg_l = float(pg_l / n_upd); v_l = float(v_l / n_upd)
        ent = float(ent / n_upd); kl = float(kl / n_upd)

        total_steps_done += steps_per_iter
        iters += 1
        # Mean reward over the rollout.
        mean_reward = float(jnp.mean(r_buf))
        mean_done = float(jnp.mean(d_buf))
        wall = time.perf_counter() - t0
        sps = total_steps_done / max(wall, 1e-6)

        if iters % log_every == 0:
            print(f"  iter {iters:4d}  steps={total_steps_done:>10,}  "
                  f"reward/step={mean_reward:.3f}  done_frac={mean_done:.3f}  "
                  f"pg={pg_l:.4f}  v={v_l:.4f}  ent={ent:.3f}  kl={kl:.3f}  "
                  f"sps={sps:>8,.0f}  wall={wall:.0f}s")
        log_rows.append({
            "iter": iters, "steps": total_steps_done,
            "reward_per_step": mean_reward, "done_frac": mean_done,
            "pg_loss": pg_l, "value_loss": v_l, "entropy": ent, "approx_kl": kl,
            "wall_s": wall, "sps": sps,
        })

        # Track + persist best-reward checkpoint (the "best" subdir).
        if mean_reward > best_reward:
            best_reward = mean_reward
            best_iter = iters
            best_dir = out_dir / "best"
            _save_checkpoint(best_dir, params_ref[0], stats, model, robot)

        if iters % save_every == 0 or total_steps_done >= cfg.total_steps:
            _save_checkpoint(out_dir, params_ref[0], stats, model, robot)
            _write_log(out_dir, log_rows)
            (out_dir / "best_reward.txt").write_text(
                f"best_iter={best_iter}  best_reward={best_reward:.4f}\n"
            )

    _save_checkpoint(out_dir, params_ref[0], stats, model, robot)
    _write_log(out_dir, log_rows)
    (out_dir / "best_reward.txt").write_text(
        f"best_iter={best_iter}  best_reward={best_reward:.4f}\n"
    )
    print(f"training done in {wall:.0f}s. final → {out_dir}, best → {out_dir/'best'} "
          f"(iter {best_iter}, reward {best_reward:.4f})")


def _conditional_reset(next_state: WalkerState, reset_state: WalkerState) -> WalkerState:
    """Where next_state.done is True, replace with reset_state."""
    done = next_state.done
    def _sel(a, b):
        if isinstance(a, jax.Array):
            # Broadcast done over leading axis.
            d = done.reshape((-1,) + (1,) * (a.ndim - 1))
            return jnp.where(d, b, a)
        return a
    return jax.tree.map(_sel, next_state, reset_state)


def _save_checkpoint(out_dir: Path, params, stats: ObsStats, model,
                     robot: RobotConfig = GO2_CONFIG) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Flatten flax params into a dict of np arrays keyed by a flat path string.
    flat = {}
    def _walk(prefix, tree):
        for k, v in tree.items() if isinstance(tree, dict) else []:
            key = f"{prefix}/{k}" if prefix else k
            if isinstance(v, dict):
                _walk(key, v)
            else:
                flat[key] = np.asarray(v)
    # `params` from flax is e.g. {"params": {...}}.
    _walk("", dict(params))
    flat["obs_mean"]  = np.asarray(stats.mean)
    flat["obs_var"]   = np.asarray(stats.m2)
    flat["obs_count"] = np.asarray(stats.count)
    np.savez(out_dir / "walker.npz", **flat)
    # Metadata.
    meta = {
        "obs_dim": OBS_DIM,
        "action_dim": N_ACTIONS,
        "v_cmd_dim": 3,
        "hidden": list(model.hidden),
        "activation": "tanh",
        "action_scale": 0.3,
        "default_qpos_legs": list(robot.standing_legs),
        "robot": robot.name,
    }
    (out_dir / "walker.json").write_text(json.dumps(meta, indent=2))


def _write_log(out_dir: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with (out_dir / "training_log.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--total-steps", type=int, default=30_000_000)
    p.add_argument("--num-envs", type=int, default=4096)
    p.add_argument("--unroll-length", type=int, default=20)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--num-minibatches", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--entropy-coef", type=float, default=0.005)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--robot", default="go2", choices=list(ROBOTS.keys()),
                   help="which legged morph to train a walker for")
    p.add_argument("--out", default=None,
                   help="output dir (default results/item01/<robot>_walker)")
    p.add_argument("--cmd-scale", type=float, default=1.0,
                   help="Multiplier on the sampled velocity command range; "
                        "use <1 for an easier early-phase curriculum.")
    p.add_argument("--init-from", default=None,
                   help="Walker checkpoint dir to load params from (curriculum "
                        "phase 2 inits from phase 1).")
    p.add_argument("--domain-rand", action="store_true",
                   help="Train with domain randomization (random base pushes + "
                        "obs noise) for mjx→regular-MuJoCo sim-to-sim robustness.")
    p.add_argument("--task", default="walk", choices=["walk", "locomote"],
                   help="walk = velocity-tracking walker; locomote = end-to-end "
                        "PPO directly on the locomote-to-target task.")
    args = p.parse_args()
    cfg = PPOConfig(
        total_steps=args.total_steps,
        num_envs=args.num_envs,
        unroll_length=args.unroll_length,
        ppo_epochs=args.ppo_epochs,
        num_minibatches=args.num_minibatches,
        learning_rate=args.lr,
        entropy_coef=args.entropy_coef,
        seed=args.seed,
    )
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    robot = ROBOTS[args.robot]
    out = Path(args.out) if args.out else (
        PROJECT_ROOT / "results" / "item01" / f"{args.robot}_walker")
    init_from = Path(args.init_from) if args.init_from else None
    if args.task == "locomote" and args.out is None:
        out = PROJECT_ROOT / "results" / "item01" / f"{args.robot}_locomote"
    run(cfg, out, cmd_scale=args.cmd_scale, init_from=init_from, robot=robot,
        domain_rand=args.domain_rand, task=args.task)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

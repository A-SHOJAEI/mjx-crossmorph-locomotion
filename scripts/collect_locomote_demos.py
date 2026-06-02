"""Collect demos from a trained locomote-to-target policy, batched in mjx, for the
cross-morphology LOCOMOTION transfer study (the real Gate C — the original
distance-predicts-transfer signal was measured on the kinematic-teleport task, now
known to be morphology-invariant; here locomotion is physical and leg kinematics
differ across the 5 quads).

Rolls the policy in LocomoteToTargetEnv at short-range targets, keeps the (obs,
action) pairs from episodes that REACH the target, and saves them in the same h5
format collect_demos.py uses (obs, actions, episode_idx; attrs morph/obs_dim/
action_dim) so the existing BC pipeline consumes them unchanged.

    uv run python item01_crossmorph/scripts/collect_locomote_demos.py \
        --robot a1 --ckpt results/item01/a1_locomote/best --n-demos 200
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import jax
import jax.numpy as jnp
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from envs.mjx_locomote_env import LocomoteToTargetEnv          # noqa: E402
from envs.go2_walker_env import ROBOTS                          # noqa: E402
from scripts.validate_mjx_locomote import load_walker_jax  # noqa: E402

OUT_DIR = PROJECT_ROOT / "results" / "item05" / "demos"


def collect(robot: str, ckpt: Path, n_demos: int, min_dist: float, max_dist: float,
            radius: float, n_envs: int, max_steps: int, seed: int) -> dict:
    env = LocomoteToTargetEnv(robot=ROBOTS[robot], target_dist_range=(min_dist, max_dist),
                              target_radius=radius, episode_length=max_steps)
    forward, _ = load_walker_jax(ckpt)

    @jax.jit
    def policy(obs):                       # deterministic mean → clean BC targets
        return jnp.clip(jax.vmap(forward)(obs), -1.0, 1.0)

    vstep = jax.vmap(env.step)

    @jax.jit
    def step_frozen(state, action):
        nxt = vstep(state, action)
        was_done = state.done
        sel = lambda a, b: jnp.where(was_done.reshape((-1,) + (1,) * (a.ndim - 1)), a, b)
        return jax.tree.map(sel, state, nxt)

    obs_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    ep_list: list[int] = []
    kept_eps = 0
    attempts = 0
    key = jax.random.PRNGKey(seed)
    while kept_eps < n_demos:
        key, k0 = jax.random.split(key)
        state = jax.vmap(env.reset)(jax.random.split(k0, n_envs))
        ep_obs = np.zeros((max_steps, n_envs, env.obs_dim), np.float32)
        ep_act = np.zeros((max_steps, n_envs, 12), np.float32)
        alive = np.zeros((max_steps, n_envs), bool)        # step counted (env not yet done)
        for t in range(max_steps):
            a = policy(state.obs)
            ep_obs[t] = np.asarray(state.obs)
            ep_act[t] = np.asarray(a)
            alive[t] = ~np.asarray(state.done)             # was alive entering this step
            state = step_frozen(state, a)
        reached = np.asarray(state.reached)
        attempts += n_envs
        for e in np.where(reached)[0]:
            if kept_eps >= n_demos:
                break
            steps = np.where(alive[:, e])[0]
            if steps.size == 0:
                continue
            last = int(steps[-1]) + 1
            obs_list.append(ep_obs[:last, e])
            act_list.append(ep_act[:last, e])
            ep_list.extend([kept_eps] * last)
            kept_eps += 1
    obs = np.concatenate(obs_list, axis=0)
    act = np.concatenate(act_list, axis=0)
    return {"morph": robot, "obs": obs, "actions": act,
            "episode_idx": np.array(ep_list, np.int64),
            "obs_dim": env.obs_dim, "action_dim": 12, "n_kept": kept_eps,
            "n_attempts": attempts, "success_rate": kept_eps / max(attempts, 1)}


def save(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("obs", data=data["obs"], compression="gzip")
        f.create_dataset("actions", data=data["actions"], compression="gzip")
        f.create_dataset("episode_idx", data=data["episode_idx"], compression="gzip")
        for k in ("morph", "obs_dim", "action_dim", "n_kept", "n_attempts", "success_rate"):
            f.attrs[k] = data[k]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", required=True, choices=list(ROBOTS.keys()))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n-demos", type=int, default=200)
    ap.add_argument("--min-dist", type=float, default=0.5)
    ap.add_argument("--max-dist", type=float, default=0.8)
    ap.add_argument("--radius", type=float, default=0.4)
    ap.add_argument("--n-envs", type=int, default=256)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    data = collect(args.robot, Path(args.ckpt), args.n_demos, args.min_dist,
                   args.max_dist, args.radius, args.n_envs, args.max_steps, args.seed)
    out = Path(args.out) if args.out else (OUT_DIR / f"{args.robot}_locomote.h5")
    save(data, out)
    print(f"{args.robot}: kept {data['n_kept']} demos, {data['obs'].shape[0]} steps, "
          f"success {data['success_rate']:.1%} → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

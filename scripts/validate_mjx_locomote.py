"""Validate the mjx locomote-to-target task: drive a trained walker with the
heading controller toward random ground targets, BATCHED in mjx, and report the
reached fraction. This is the decisive check that the morphology-dependent
locomotion task is viable in mjx (where the walkers are competent) — the basis
for replacing the kinematic teleport.

    uv run python item01_crossmorph/scripts/validate_mjx_locomote.py \
        --robot anymal_c --ckpt results/item01/anymal_c_walker/best --n-envs 256
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from envs.mjx_locomote_env import LocomoteToTargetEnv, locomote_command  # noqa: E402
from envs.go2_walker_env import ROBOTS                                    # noqa: E402


def load_walker_jax(ckpt: Path):
    """JAX forward pass for a walker checkpoint (mirrors the numpy _LoadedWalker:
    obs normalization → tanh trunk Dense_0/Dense_1 → actor head Dense_2)."""
    npz = np.load(Path(ckpt) / "walker.npz")
    p = {k: jnp.asarray(npz[k]) for k in npz.files}
    obs_mean, obs_var = p["obs_mean"], p["obs_var"]
    W0, b0 = p["params/Dense_0/kernel"], p["params/Dense_0/bias"]
    W1, b1 = p["params/Dense_1/kernel"], p["params/Dense_1/bias"]
    W2, b2 = p["params/Dense_2/kernel"], p["params/Dense_2/bias"]
    log_std = p.get("params/log_std", jnp.zeros((W2.shape[-1],), jnp.float32))

    def forward(walker_obs):
        x = (walker_obs - obs_mean) / jnp.sqrt(jnp.maximum(obs_var, 1e-4))
        x = jnp.tanh(x @ W0 + b0)
        x = jnp.tanh(x @ W1 + b1)
        return x @ W2 + b2

    return forward, log_std


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="anymal_c", choices=list(ROBOTS.keys()))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n-envs", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--radius", type=float, default=0.5)
    ap.add_argument("--min-dist", type=float, default=1.5)
    ap.add_argument("--max-dist", type=float, default=3.0)
    ap.add_argument("--episode-len", type=int, default=400)
    ap.add_argument("--max-vx", type=float, default=1.0)
    ap.add_argument("--policy-type", choices=["walker_heading", "end2end"],
                    default="walker_heading",
                    help="walker_heading = trained velocity-walker + heading controller "
                         "(reads cmd from target obs); end2end = a policy trained directly "
                         "on LocomoteToTargetEnv (applies to the locomote obs as-is).")
    args = ap.parse_args()

    env = LocomoteToTargetEnv(robot=ROBOTS[args.robot], target_radius=args.radius,
                              target_dist_range=(args.min_dist, args.max_dist),
                              episode_length=args.episode_len, max_vx=args.max_vx)
    forward, log_std = load_walker_jax(Path(args.ckpt))
    stochastic = not args.deterministic

    end2end = args.policy_type == "end2end"

    @jax.jit
    def policy(obs, key):
        if end2end:
            # Policy trained directly on the locomote task: apply to the obs as-is.
            policy_in = obs
        else:
            # Velocity-walker + heading controller: derive the cmd from the target obs.
            cmd = locomote_command(obs, max_vx=env.max_vx, kp_yaw=env.kp_yaw)  # (B,3)
            policy_in = jnp.concatenate([obs[:, :45], cmd], axis=-1)
        mean = jax.vmap(forward)(policy_in)
        if stochastic:
            mean = mean + jax.random.normal(key, mean.shape) * jnp.exp(log_std)
        return jnp.clip(mean, -1.0, 1.0)

    vstep = jax.vmap(env.step)

    @jax.jit
    def step_frozen(state, action):
        # Freeze envs that are already done (don't step them further) so a fallen
        # robot's physics can't diverge to NaN and contaminate the measurement.
        nxt = vstep(state, action)
        was_done = state.done
        sel = lambda a, b: jnp.where(was_done.reshape((-1,) + (1,) * (a.ndim - 1)), a, b)
        return jax.tree.map(sel, state, nxt)

    key = jax.random.PRNGKey(args.seed)
    key, k0 = jax.random.split(key)
    state = jax.vmap(env.reset)(jax.random.split(k0, args.n_envs))
    init_dist = np.asarray(state.dist)

    reached = jnp.zeros((args.n_envs,), dtype=jnp.bool_)
    for t in range(env.episode_length):
        key, k = jax.random.split(key)
        action = policy(state.obs, k)
        state = step_frozen(state, action)
        reached = reached | state.reached

    reached = np.asarray(reached)
    final_dist = np.asarray(state.dist)
    print(f"robot={args.robot}  ckpt={args.ckpt}  n_envs={args.n_envs}  "
          f"radius={args.radius}  episode_len={env.episode_length}")
    print(f"  reached fraction : {reached.mean():.3f}")
    print(f"  init dist (mean) : {init_dist.mean():.2f} m  [{init_dist.min():.2f},"
          f" {init_dist.max():.2f}]")
    print(f"  final dist (mean): {final_dist.mean():.2f} m  "
          f"(reached ones → ~<= {args.radius})")
    print(f"  progress (mean)  : {(init_dist - final_dist).mean():.2f} m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

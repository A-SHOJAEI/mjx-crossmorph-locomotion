"""Deploy a trained PPO walker in REGULAR MuJoCo (mj_step) on its own scene — the
sim-to-sim survival test for the mjx→regular-MuJoCo gap.

Walkers are trained in mjx; the locomote-to-target task and demo collection run in
regular MuJoCo. A walker that walks in mjx may still fall in regular MuJoCo because
of solver/integrator differences. This script rolls a walker out under regular
mj_step on its own training scene and reports forward progress, uprightness, whether
it fell, and how many steps it survived. Used to validate that domain-randomized
training closes the gap (a non-DR anymal_c walker fell at step ~111).

Usage:
    uv run python item01_crossmorph/scripts/deploy_walker.py \
        --ckpt results/item01/anymal_c_walker_dr/best --steps 250 --vx 0.6
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from envs.expert_policies import _load_go2_walker  # noqa: E402

MEN = PROJECT_ROOT / "envs" / "mujoco_menagerie"
# Each walker is deployed on the SAME scene it trained on (scene_mjx.xml — position
# actuators), so the hinge-joint order matches the training joint_qpos_addr exactly.
SCENES = {
    "go2": MEN / "unitree_go2" / "scene_mjx.xml",
    "anymal_c": MEN / "anybotics_anymal_c" / "scene_mjx.xml",
}


def _yaw(q: np.ndarray) -> float:
    return float(np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]),
                            1 - 2 * (q[2] * q[2] + q[3] * q[3])))


def deploy(ckpt: Path, steps: int = 250, vx: float = 0.6, seed: int = 0,
           frame_skip: int = 4, stochastic: bool = True) -> dict:
    walker = _load_go2_walker(ckpt)
    walker.stochastic = stochastic
    walker._rng = np.random.default_rng(seed)
    robot = walker.meta.get("robot", "go2")
    scene = SCENES.get(robot)
    if scene is None:
        return {"robot": robot, "error": f"no deploy scene registered for {robot!r}"}

    m = mujoco.MjModel.from_xml_path(str(scene))
    # Replicate the training solver settings (go2_walker_env.py:197-199). The mjx
    # scene XML declares iterations=1/ls=4, but training OVERRIDES to Newton/4/6 before
    # building the mjx model — so a faithful regular-MuJoCo deploy must match, else the
    # weaker deploy solver resolves contacts poorly and the gait destabilizes.
    m.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
    m.opt.iterations = 4
    m.opt.ls_iterations = 6
    d = mujoco.MjData(m)
    # Hinge joints in model order — matches the training env's joint_qpos_addr.
    hinge = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    qadr = np.array([m.jnt_qposadr[j] for j in hinge])
    vadr = np.array([m.jnt_dofadr[j] for j in hinge])
    # One position actuator per hinge joint, same order.
    act_for_joint = {int(m.actuator_trnid[a, 0]): a for a in range(m.nu)}
    act_idx = np.array([act_for_joint[j] for j in hinge])
    if any(j not in act_for_joint for j in hinge):
        return {"robot": robot, "error": "missing actuator for a hinge joint"}

    # Initial standing pose: prefer the scene keyframe; else legs at the walker's
    # standing pose with the base lifted.
    if m.nkey > 0:
        d.qpos[:] = m.key_qpos[0]
    else:
        d.qpos[:] = 0.0
        d.qpos[qadr] = walker.DEFAULT_QPOS_LEGS
        d.qpos[2] = 0.55
        d.qpos[3] = 1.0
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)

    z0 = float(d.qpos[2]); x0 = float(d.qpos[0]); y0 = float(d.qpos[1])
    yaw0 = _yaw(d.qpos[3:7])
    walker.reset_action()
    v_cmd = np.array([vx, 0.0, 0.0], dtype=np.float32)
    upright: list[float] = []
    fell = False

    for _ in range(steps):
        base_quat = d.qpos[3:7].copy()
        lin = d.qvel[0:3].copy(); ang = d.qvel[3:6].copy()
        jq = d.qpos[qadr].copy(); jv = d.qvel[vadr].copy()
        obs = walker._build_obs(base_quat, lin, ang, jq, jv, v_cmd)
        ctrl = walker.act(obs, v_cmd)            # joint position targets (hinge order)
        d.ctrl[act_idx] = ctrl
        for _ in range(frame_skip):
            mujoco.mj_step(m, d)
        pg = walker._projected_gravity(d.qpos[3:7])
        upright.append(float(-pg[2]))            # ~1 upright, <0 flipped
        if d.qpos[2] < 0.4 * z0:
            fell = True
            break

    dx, dy = d.qpos[0] - x0, d.qpos[1] - y0
    fwd = float(dx * np.cos(yaw0) + dy * np.sin(yaw0))   # along initial heading
    return {
        "robot": robot, "ckpt": str(ckpt),
        "forward_m": round(fwd, 3),
        "total_disp_m": round(float(np.hypot(dx, dy)), 3),
        "mean_upright": round(float(np.mean(upright)) if upright else 0.0, 3),
        "fell": fell, "steps": len(upright), "z0": round(z0, 2),
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="walker checkpoint dir")
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--vx", type=float, default=0.6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-seeds", type=int, default=1,
                   help="average survival over N seeds (stochastic policy)")
    p.add_argument("--deterministic", action="store_true",
                   help="use the action mean (no exploration noise)")
    args = p.parse_args()
    results = []
    for s in range(args.n_seeds):
        r = deploy(Path(args.ckpt), steps=args.steps, vx=args.vx, seed=args.seed + s,
                   stochastic=not args.deterministic)
        results.append(r)
        print(f"  seed {args.seed + s}: {r}", flush=True)
    if args.n_seeds > 1 and "error" not in results[0]:
        survived = np.mean([r["steps"] for r in results])
        fell_frac = np.mean([1.0 if r["fell"] else 0.0 for r in results])
        fwd = np.mean([r["forward_m"] for r in results])
        print(f"\n{args.n_seeds} seeds: mean_steps={survived:.0f}/{args.steps}  "
              f"fell_frac={fell_frac:.2f}  mean_forward={fwd:.3f}m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

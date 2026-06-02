"""mjx locomote-to-target env — the morphology-DEPENDENT replacement for the
velocity-base kinematic teleport (`unified_env._vel_base`).

The teleport integrated the base kinematically (legs never actuated) so every
morphology scored identically → it could not express morphology. Here the robot
physically walks to a ground target by actuating its legs through a trained PPO
walker; success depends on the body. We build it in **mjx** (not regular MuJoCo)
because the walkers are competent in mjx but fall in regular MuJoCo (a physics
sim-to-sim gap that perturbation-DR does not close) — keeping train + task in the
same simulator removes that domain gap as a confound and lets demo collection /
eval run GPU-batched.

Subclasses :class:`Go2WalkerEnv` to reuse all the physics (substeps, feet contact,
NaN guard, proprioception). The only changes:
  * the state carries a world-frame xy ``target`` (sampled at reset),
  * the last 3 observation dims are the target direction (2, body frame) + distance
    (1) INSTEAD of the walker's velocity command — so a heading controller can read
    its command straight out of the obs (see ``locomote_command`` below),
  * reward = progress-to-target + reach bonus + uprightness; done on reach / fall /
    timeout.

Action interface is unchanged from the walker: 12-D joint targets, ctrl =
standing_legs + ACTION_SCALE * clip(action). So the same network shape transfers,
and the per-morph walker is a valid demo expert.
"""
from __future__ import annotations

from typing import Any

import flax.struct
import jax
import jax.numpy as jnp
from mujoco import mjx

from envs.go2_walker_env import (
    Go2WalkerEnv, RobotConfig, GO2_CONFIG,
    OBS_DIM, N_ACTIONS, N_JOINTS, ACTION_SCALE, FRAME_SKIP,
    _projected_gravity, _quat_to_mat,
)


@flax.struct.dataclass
class LocomoteState:
    """Rollout state: WalkerState fields + a world-frame xy goal and a reached flag."""
    data: Any
    key: jax.Array
    target: jax.Array          # (2,) world-frame xy goal
    last_action: jax.Array     # (12,)
    last_qvel: jax.Array       # (nv,)
    feet_air_time: jax.Array   # (4,)
    feet_in_contact: jax.Array # (4,) bool
    step_count: jax.Array      # ()
    reward: jax.Array          # ()
    done: jax.Array            # () bool
    obs: jax.Array             # (OBS_DIM,)
    reached: jax.Array         # () bool — target reached at any point this episode
    dist: jax.Array            # () current xy distance to target


class LocomoteToTargetEnv(Go2WalkerEnv):

    def __init__(self, *, robot: RobotConfig = GO2_CONFIG, episode_length: int = 400,
                 target_radius: float = 0.5, target_dist_range: tuple = (1.5, 3.0),
                 max_vx: float = 1.0, kp_yaw: float = 1.5,
                 random_push: bool = False) -> None:
        super().__init__(robot=robot, episode_length=episode_length,
                         random_push=random_push)
        self.target_radius = float(target_radius)
        self.target_dist_range = tuple(target_dist_range)
        self.max_vx = float(max_vx)
        self.kp_yaw = float(kp_yaw)

    # -- observation -----------------------------------------------------
    def _target_dir_dist_body(self, data, target) -> jax.Array:
        """Target direction (unit, body frame xy) + distance — the last 3 obs dims."""
        base_xy = data.xpos[self.base_bid, :2]
        rot = _quat_to_mat(data.xquat[self.base_bid])          # world<-body
        to_t_world = jnp.array([target[0] - base_xy[0],
                                target[1] - base_xy[1], 0.0], dtype=jnp.float32)
        to_t_body = rot.T @ to_t_world                          # into body frame
        dist = jnp.linalg.norm(to_t_body[:2])
        dir_body = to_t_body[:2] / jnp.maximum(dist, jnp.float32(1e-6))
        return jnp.concatenate([dir_body, dist[None]])

    def _observe_loco(self, data, target, last_action) -> jax.Array:
        base_quat = data.xquat[self.base_bid]
        proj_grav = _projected_gravity(base_quat)
        rot = _quat_to_mat(base_quat)
        lin_body = rot.T @ data.qvel[:3]
        ang_body = rot.T @ data.qvel[3:6]
        q_legs = data.qpos[self.joint_qpos_addr] - self.standing_legs
        qv_legs = data.qvel[self.joint_qvel_addr]
        tgt = self._target_dir_dist_body(data, target)
        return jnp.concatenate([proj_grav, lin_body, ang_body,
                                q_legs, qv_legs, last_action, tgt])

    # -- target sampling -------------------------------------------------
    def _sample_target(self, key) -> jax.Array:
        kd, kth = jax.random.split(key)
        dist = jax.random.uniform(kd, (), minval=self.target_dist_range[0],
                                  maxval=self.target_dist_range[1])
        # Any direction in the plane — the policy must steer, not just walk forward.
        th = jax.random.uniform(kth, (), minval=-jnp.pi, maxval=jnp.pi)
        return jnp.array([dist * jnp.cos(th), dist * jnp.sin(th)], dtype=jnp.float32)

    # -- reset -----------------------------------------------------------
    def reset(self, key: jax.Array) -> LocomoteState:
        k_t, k_q, key = jax.random.split(key, 3)
        target = self._sample_target(k_t)
        jitter = jax.random.uniform(k_q, (N_JOINTS,), minval=-0.05,
                                    maxval=0.05).astype(jnp.float32)
        data = self._cpu_data_template
        qpos = data.qpos.at[self.joint_qpos_addr].add(jitter)
        data = data.replace(qpos=qpos, qvel=jnp.zeros_like(data.qvel))
        data = mjx.forward(self.mjx_model, data)
        la = jnp.zeros((N_ACTIONS,), dtype=jnp.float32)
        obs = self._observe_loco(data, target, la)
        dist = jnp.linalg.norm(target - data.xpos[self.base_bid, :2])
        return LocomoteState(
            data=data, key=key, target=target, last_action=la,
            last_qvel=jnp.zeros_like(data.qvel),
            feet_air_time=jnp.zeros((4,), dtype=jnp.float32),
            feet_in_contact=jnp.ones((4,), dtype=jnp.bool_),
            step_count=jnp.int32(0), reward=jnp.float32(0.0),
            done=jnp.bool_(False), obs=obs, reached=jnp.bool_(False), dist=dist,
        )

    # -- step ------------------------------------------------------------
    def step(self, state: LocomoteState, action: jax.Array) -> LocomoteState:
        action = jnp.clip(action, -1.0, 1.0)
        ctrl = self.standing_legs + ACTION_SCALE * action

        def _step_once(data, _):
            data = data.replace(ctrl=ctrl)
            return mjx.step(self.mjx_model, data), None
        data, _ = jax.lax.scan(_step_once, state.data, None, length=FRAME_SKIP)

        base_xy = data.xpos[self.base_bid, :2]
        dist = jnp.linalg.norm(state.target - base_xy)
        reached_now = dist < self.target_radius

        height = data.xpos[self.base_bid, 2]
        proj = _projected_gravity(data.xquat[self.base_bid])
        roll = jnp.arctan2(proj[1], jnp.clip(-proj[2], a_min=1e-6))
        pitch = jnp.arctan2(-proj[0], jnp.clip(-proj[2], a_min=1e-6))
        fell = ((height < self.robot.term_height)
                | (jnp.abs(roll) > self.rewards.roll_max)
                | (jnp.abs(pitch) > self.rewards.pitch_max))
        truncated = state.step_count + 1 >= self.episode_length
        # Reward (PPO trains directly on this): DENSE velocity-tracking toward the goal —
        # the same mechanism that made the velocity-walker learnable, but the desired
        # body-frame velocity points at the target. A static robot tracks poorly (the
        # desired speed is nonzero), moving-toward-target tracks well → the gradient
        # drives motion WITHOUT a static bonus (which would re-create the stand-still
        # optimum). Plus reach bonus and an explicit fall penalty for stable walking.
        rot = _quat_to_mat(data.xquat[self.base_bid])
        to_t_world = jnp.array([state.target[0] - base_xy[0],
                                state.target[1] - base_xy[1], 0.0], dtype=jnp.float32)
        dir_body = (rot.T @ to_t_world)[:2] / jnp.maximum(dist, jnp.float32(1e-6))
        desired_speed = jnp.minimum(jnp.float32(0.6), jnp.float32(0.8) * dist)
        desired_v = dir_body * desired_speed
        vel_body = (rot.T @ data.qvel[:3])[:2]
        track = jnp.exp(-jnp.sum((vel_body - desired_v) ** 2) / jnp.float32(0.25))
        reward = (jnp.float32(1.5) * track
                  + reached_now.astype(jnp.float32) * jnp.float32(10.0)
                  - fell.astype(jnp.float32) * jnp.float32(5.0))

        obs = self._observe_loco(data, state.target, action)
        nonfinite = (~jnp.isfinite(height)) | jnp.any(~jnp.isfinite(obs))
        done = fell | reached_now | truncated | nonfinite
        reward = jnp.where(nonfinite | ~jnp.isfinite(reward), jnp.float32(-1.0), reward)
        obs = jnp.where(jnp.isfinite(obs), obs, jnp.float32(0.0))
        feet_in_contact = self._feet_in_contact(data)

        return LocomoteState(
            data=data, key=state.key, target=state.target, last_action=action,
            last_qvel=data.qvel, feet_air_time=state.feet_air_time,
            feet_in_contact=feet_in_contact, step_count=state.step_count + 1,
            reward=reward, done=done, obs=obs,
            reached=state.reached | reached_now, dist=dist,
        )


def locomote_command(obs: jax.Array, max_vx: float = 0.6,
                     kp_yaw: float = 1.0, max_wz: float = 0.5) -> jax.Array:
    """Heading controller, as a pure function of the locomote obs. Reads the
    target direction/distance (last 3 dims, body frame) and returns the walker's
    (vx, vy, ωz) velocity command. The demo expert composes this with the trained
    walker: walker_obs = concat(obs[:45], locomote_command(obs)).

    CRITICAL: the command MUST stay inside the walker's training distribution
    (VX∈[0.3,1.0], WZ∈[-0.5,0.5]) or the walker cannot track it. So ωz is capped
    to ±max_wz (=training WZ range), and forward speed is gated by how well the
    robot faces the target (cos of the heading error) — turn first, then walk —
    instead of driving forward while still mis-aimed."""
    target_dir = obs[..., 45:47]
    target_dist = obs[..., 47]
    heading_err = jnp.arctan2(target_dir[..., 1], target_dir[..., 0])
    omega = jnp.clip(kp_yaw * heading_err, -max_wz, max_wz)
    facing = jnp.clip(jnp.cos(heading_err), 0.0, 1.0)         # 1 when aimed, 0 when ⟂/behind
    vx = jnp.clip(0.8 * target_dist, 0.3, max_vx) * facing
    vy = jnp.zeros_like(vx)
    return jnp.stack([vx, vy, omega], axis=-1)

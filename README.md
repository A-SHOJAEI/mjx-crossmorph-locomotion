# mjx Cross-Morphology Locomotion (from scratch)

A self-contained, GPU-batched (MuJoCo **mjx** / JAX) pipeline for training and
transferring **joint-space quadruped locomotion-to-target** policies across multiple
morphologies — built from scratch (no external RL framework) as part of an NSF CAREER
preliminary study on transferable deliberative planning for heterogeneous robots.

> **Status / context.** In the parent project this locomotion stack is being superseded
> by [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground) (which
> ships tuned, sim-to-real locomotion envs + policies for Go1/Spot/Barkour/G1/H1). This
> folder is preserved as a standalone demonstration of the from-scratch engineering: the
> parametrized mjx env, the dense-reward recipe, the scene generator, and the collision
> handling that make per-morph locomotion learnable directly in mjx.

## What's here

```
envs/
  go2_walker_env.py     Parametrized mjx walker env (RobotConfig per morph: scene, standing
                        pose, foot bodies, base body, termination height, collision trim).
                        Velocity-tracking PPO walker. NaN-guarded. 5 quads registered
                        (go2, anymal_c, a1, go1, spot).
  mjx_locomote_env.py   LocomoteToTargetEnv (subclasses the walker env): a *real* joint-space
                        locomote-to-target task — the robot physically walks to a ground
                        target by actuating its legs. Dense velocity-tracking-toward-target
                        reward; the last 3 obs dims are target dir+dist (body frame).
scripts/
  train_locomote.py     PPO (mjx, 4096 envs, ~30M steps, ~10 min/GPU). `--task locomote`
                        trains the locomote policy directly from scratch; `--task walk`
                        trains a velocity walker; `--robot {go2,anymal_c,a1,go1,spot}`;
                        `--init-from`, `--domain-rand`.
  make_mjx_scene.py     Generate an mjx-compatible scene_mjx.xml from a Menagerie robot XML
                        (patches <option> to pyramidal/iter1/ls5/eulerdamp-off; adds floor).
  deploy_walker.py      Roll a trained walker in *regular* MuJoCo (sim-to-sim survival test).
  validate_mjx_locomote.py  Batched reached-fraction eval in mjx (walker+heading OR end2end).
  collect_locomote_demos.py Collect (obs, action) demos from reached episodes → HDF5.
```

## Key engineering ideas (the parts that were non-obvious)

1. **From-scratch dense-reward recipe.** Training locomote-to-target directly from scratch
   collapses to a stand-still local optimum under a sparse progress reward. A **dense
   velocity-tracking-toward-target** reward (`1.5·exp(−‖v_body − v_desired‖²/0.25) +
   10·reach − 5·fall`, with `v_desired = dir_to_target · min(0.6, 0.8·dist)`) bootstraps
   walking the way velocity-tracking does, *without* needing a separately-trained walker.
2. **Scene generator + collision trim.** Auto-generated mjx scenes keep the full
   per-segment leg collision → the contact buffer explodes (16 GB, ~3k sps, or OOM).
   `RobotConfig.trim_collision` zeroes contype/conaffinity on every geom except the floor
   + foot bodies → ~2.5 GB, ~18k sps, feet still contact the floor.
3. **mjx↔MuJoCo sim-to-sim gap.** mjx-trained walkers can fall in regular MuJoCo (a
   physics gap, not a solver/perturbation issue); keeping train + task in mjx removes it.

## Results (this pipeline)

Per-morph locomote-to-target policies trained from scratch (mjx PPO, 30M steps), reached
fraction at 0.5–0.8 m targets:

| morph | PPO reward | reached @0.5–0.8m |
|-------|-----------|-------------------|
| anymal_c | 1.06 | **99.6%** |
| a1 | 1.13 | 85% |
| go1 | 1.14 | 81% |
| go2 | 0.93 | 21% (small/light → hardest) |
| spot | — | mjx-OOM (heavier collision; deferred) |

See `results/RESULTS.md` for the full numbers and the cross-morphology transfer study
that consumes these policies (the scientific finding lives in the parent project).

## Dependencies & running

- Python 3.12, **MuJoCo 3.2.x**, `mujoco-mjx`, JAX (+CUDA), `flax`, `optax`, `numpy`, `h5py`.
- [`mujoco_menagerie`](https://github.com/google-deepmind/mujoco_menagerie) robot models —
  clone into `envs/mujoco_menagerie/` (git submodule). The generated `scene_mjx.xml` files
  live alongside each robot.

```bash
# 1. generate an mjx scene (once per new robot)
python scripts/make_mjx_scene.py --dir envs/mujoco_menagerie/unitree_a1 --base a1.xml --validate
# 2. train a locomote-to-target policy from scratch
python scripts/train_locomote.py --robot a1 --task locomote --total-steps 30000000
# 3. evaluate reached fraction
python scripts/validate_mjx_locomote.py --robot a1 --ckpt results/a1_locomote/best --policy-type end2end
# 4. collect demos for transfer
python scripts/collect_locomote_demos.py --robot a1 --ckpt results/a1_locomote/best --n-demos 200
```

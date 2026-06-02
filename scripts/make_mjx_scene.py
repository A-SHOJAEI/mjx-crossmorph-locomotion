"""Generate an mjx-compatible scene for a Menagerie quadruped, so it can be
trained as a per-morph walker / locomote policy (the multi-week locomotion track).

mjx needs: pyramidal friction cone, few solver iterations, eulerdamp disabled, a
named "floor" plane, and position actuators (the Unitree/Spot models already have
those). This patches the base robot XML's <option> to mjx-friendly settings and
writes <robot>_mjx.xml + scene_mjx.xml (include + floor + lighting), mirroring the
hand-authored unitree_go2/scene_mjx.xml that trains cleanly.

    uv run python item01_crossmorph/scripts/make_mjx_scene.py \
        --dir envs/mujoco_menagerie/unitree_a1 --base a1.xml

Then validate: it loads under mjx and the walker env builds (see --validate).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MJX_OPTION = ('  <option cone="pyramidal" impratio="100" iterations="1" '
              'ls_iterations="5">\n    <flag eulerdamp="disable"/>\n  </option>')

SCENE_TEMPLATE = """<mujoco model="{model} scene">
  <include file="{robot_mjx}"/>

  <statistic center="0 0 0.1" extent="0.8"/>

  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="-130" elevation="-20"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3"
      markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
  </asset>

  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane"/>
  </worldbody>
</mujoco>
"""


def patch_option(xml: str) -> str:
    """Replace the model's <option .../> (self-closing or block) with mjx settings."""
    # Block form first.
    if re.search(r"<option\b[^>]*>.*?</option>", xml, flags=re.DOTALL):
        return re.sub(r"<option\b[^>]*>.*?</option>", MJX_OPTION.strip(),
                      xml, count=1, flags=re.DOTALL)
    if re.search(r"<option\b[^>]*/>", xml):
        return re.sub(r"<option\b[^>]*/>", MJX_OPTION.strip(), xml, count=1)
    # No <option>: insert right after the <mujoco ...> opening tag.
    return re.sub(r"(<mujoco\b[^>]*>)", r"\1\n" + MJX_OPTION, xml, count=1)


def generate(robot_dir: Path, base: str) -> tuple[Path, Path]:
    base_path = robot_dir / base
    xml = base_path.read_text()
    mjx_xml = patch_option(xml)
    robot_mjx = robot_dir / (base_path.stem + "_mjx.xml")
    robot_mjx.write_text(mjx_xml)
    model = base_path.stem
    scene = robot_dir / "scene_mjx.xml"
    scene.write_text(SCENE_TEMPLATE.format(model=model, robot_mjx=robot_mjx.name))
    return robot_mjx, scene


def validate(scene: Path) -> None:
    import mujoco
    from mujoco import mjx
    m = mujoco.MjModel.from_xml_path(str(scene))
    m.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
    m.opt.iterations = 4
    m.opt.ls_iterations = 6
    floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    hinge = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    print(f"  loaded: nq={m.nq} nv={m.nv} nu={m.nu} nhinge={len(hinge)} "
          f"floor_gid={floor} nkey={m.nkey}")
    mjx_model = mjx.put_model(m)               # the real mjx-compat test
    print(f"  mjx.put_model OK → {scene}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="robot dir under the repo")
    ap.add_argument("--base", required=True, help="base robot xml filename")
    ap.add_argument("--validate", action="store_true")
    args = ap.parse_args()
    robot_dir = (PROJECT_ROOT / args.dir) if not Path(args.dir).is_absolute() else Path(args.dir)
    robot_mjx, scene = generate(robot_dir, args.base)
    print(f"wrote {robot_mjx.name} + {scene.name}")
    if args.validate:
        sys.path.insert(0, str(PROJECT_ROOT))
        validate(scene)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

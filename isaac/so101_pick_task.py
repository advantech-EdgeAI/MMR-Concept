"""SO-101 yogurt pick -> KLT drop, for the Isaac Sim SCRIPT EDITOR (GUI).

Window > Script Editor > open this file > Run (Ctrl+Enter). A "SO-101 Pick Task"
window opens: place the yogurt with the X/Y sliders (or drag it in the viewport
with the timeline stopped, then "Read from viewport"), then press "Run pick task".

Flow (async, the GUI stays live and you can watch it):
  1. Stop the timeline (resets every body to its authored state), open STAGE_PATH
     if it is not the current stage, apply the session-layer overrides
     (validated multirun config, never saved into the USD file unless you save
     the session layer yourself).
  2. Play, drive SO-101 to the HOME pose (USD drive targets) and verify.
  3. Reset the yogurt to its initial pose (+ optional offset/jitter).
  4. Pitch -60 -> 4-leg cuRobo approach -> close jaw -> grasp check -> attach ->
     lift -> turn Rotation to TURN_DEG -> release into small_KLT.
  5. Collision-aware cuRobo return to HOME (also after a failure) and verify.

Ported from /workspaces/so101_pitch_v32_multirun.py with the flags
  --turn-deg -105 --turn-steps 360 --turn-smooth --anchor-amr
  --anchor-quat 1.0,-0.00008,-0.02976,0.00127 --turn-guard --return-slow 4
  --tcp-descend-m 0.015 --arm-accel-drive 700,7,Rotation --klt-length-fit-amr 1.0
  --deactivate-prims /root/RoomScene
(no recording / dataset). cuRobo MotionGen is built once (~20-40 s, the GUI
freezes during warmup) and cached in `builtins`, so re-running is fast.
Re-running while a previous run is active cancels the previous run.
To abort from the Script Editor:  import builtins; builtins._SO101_TASK.cancel()
Log: also written to LOG_PATH.
"""
import asyncio, builtins, math, os, time
import sys
# cuRobo is a requirement: install it for Isaac Sim's Python (README, Requirements).
# If it is not on that Python's path, name its folder(s) in MMR_EXTRA_SYSPATH (os.pathsep-separated).
_EXTRA = os.environ.get("MMR_EXTRA_SYSPATH") or "/workspaces/curobo_isaac62/vendor312:/workspaces/curobo_isaac62/src"  # author's machine
for _p in reversed([p for p in _EXTRA.split(os.pathsep) if os.path.isdir(p)]):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import numpy as np
import torch
import omni.usd, omni.kit.app, omni.timeline
from pxr import Usd, UsdGeom, UsdShade, UsdUtils, Gf, UsdPhysics, PhysxSchema, PhysicsSchemaTools
from omni.physx import get_physx_interface, get_physx_simulation_interface, get_physx_scene_query_interface
from isaacsim.core.prims import Articulation, RigidPrim
# cuRobo 0.7.7 calls wp.torch.device_from_torch; the warp in Isaac Sim 6.2 has it only as wp.device_from_torch
import types
import warp as _wp
if not hasattr(_wp, "torch"):
    _wp.torch = types.SimpleNamespace(device_from_torch=_wp.device_from_torch)
try:
    from curobo.types.base import TensorDeviceType
    from curobo.types.robot import JointState
    from curobo.types.math import Pose
    from curobo.geom.types import WorldConfig, Cuboid
    from curobo.util_file import load_yaml
    from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig, MotionGenPlanConfig
except ImportError as _e:
    raise ImportError(f"cannot import cuRobo ({_e}). Install it for Isaac Sim's Python "
                      "(README, Requirements), then restart Isaac Sim.") from _e

# ============================== CONFIG ======================================
# mmr.py load passes its own path in; the Script Editor gives none, so set MMR_SCENE_DIR if the repo is elsewhere
_HERE = os.path.dirname(globals().get("_MMR_SCRIPT_PATH", "/workspaces/MMR-Concept/isaac/so101_pick_task.py"))
_SCENE_DIR = os.environ.get("MMR_SCENE_DIR", os.path.join(os.path.dirname(_HERE), "scene", "Sunny_2F"))
STAGE_PATH = os.path.join(_SCENE_DIR, os.environ.get("MMR_STAGE_FILE", "amr_arm_demo.usd"))  # opened if not already current
DEMO_CAMERA = "/root/cam3"          # `mmr.py load` switches the viewport to this camera
CFG_PATH   = os.path.join(_SCENE_DIR, os.environ.get("MMR_CUROBO_CFG", "so101_workshop_curobo.yml"))
_LOG_DIR   = os.environ.get("MMR_LOG_DIR", os.path.join(os.path.dirname(_HERE), "logs"))
os.makedirs(_LOG_DIR, exist_ok=True)
LOG_PATH   = os.path.join(_LOG_DIR, "so101_script_editor.log")
TURN_TRACE_PATH = os.path.join(_LOG_DIR, "so101_turn_trace.csv")   # per-command Rotation/contacts/bottle trace of the last turn
# Room decoration that is slow to load into PhysX (1060 of the room's 1152 meshes are Dahlia
# flowers). Floor, walls, windows, doors, tables and chairs stay. [] = full room.
DEACTIVATE_PRIMS = ["/root/RoomScene/" + n for n in (
    "Dahlia_flowers", "Indoor_plant", "Hosta_plantaginea",
    "plant1", "Catalpa_Bignonioides2", "Catalpa_Bignonioides2_001",
    "Catalpa_Bignonioides2_002", "Catalpa_Bignonioides2_003", "Catalpa_Bignonioides2_004",
    "Catalpa_Bignonioides2_005", "Catalpa_Bignonioides2_006", "yougurt_shaded",
    "yougurt_shaded_01",
)] + [
    # AMR camera/lidar ROS graphs: unused here, and every Play leaks their render products
    # (132 after ~12 plays), which slows Isaac Sim down more and more until it is restarted.
    "/root/AMR50_v3_Advantech/" + n for n in ("front_hawk", "right_hawk", "left_hawk", "ros_lidars")]
YOGURT_OFFSET_BASE_M = (0.0, 0.0)            # fixed X,Y offset in SO-101 base frame (m)
YOGURT_JITTER_M = 0.0                        # random disc radius (m, +X half), 0 = exact initial pose
SEED = None                                  # int for reproducible jitter
TURN_DEG = -105.0
TURN_STEPS = 360
TURN_SMOOTH = True
TURN_GUARD = True
TURN_GUARD_LAG_DEG = 6.0     # min lag for a stall (Isaac 6.2 peak tracking lag reaches ~7 deg with no contact)
TURN_GUARD_STALL_WIN = 10     # steps: stall = joint advanced < TURN_GUARD_STALL_RATIO of the command over this window
TURN_GUARD_STALL_RATIO = 0.3
TURN_GUARD_BACKOFF_DEG = 2.0
RETURN_SLOW = 2.0
# Trajectory points per PHYSICS step. The GUI runs 2 physics steps per frame; sending one
# point per frame made the arm move at half the planned speed.
MOTION_SPEED = 1.0

TCP_DESCEND_M = 0.015
ANCHOR_AMR = True
ANCHOR_QUAT_WXYZ = (1.0, -0.00008, -0.02976, 0.00127)
ARM_ACCEL_DRIVE = None   # (stiffness, damping, joints) or None
KLT_LENGTH_FIT_AMR_CM = 1.0                  # None to keep the authored KLT
HOME_TOL_DEG = 0.5                           # start pose must be within this (max |err| over joints)
STOP_TIMELINE_AT_END = False
FORCE_REBUILD_CUROBO = False
# ============================================================================

ROBOT = "/root/SO101_imported/robot"
BASE = ROBOT + "/base"
YOGURT = "/root/yougurt_shaded_01"
GRIPPER_LINK = ROBOT + "/gripper"
MOVING_JAW_LINK = ROBOT + "/jaw"
AMR_BODY = "/root/AMR50_v3_Advantech"
SMALL_KLT = "/root/small_KLT_01"
ATTACH_JOINT = "/root/YogurtToFixedJaw_Attach"
ANCHOR_JOINT = "/World/AMRToWorldAnchor"
# Isaac Sim 6.2: the arm articulation (root robot/base, 0.147 kg) hangs on the AMR articulation through a
# maximal FixedJoint (/Graph/ArmToAMRJoint). In 6.2 that coupling diverges during the turn (bare-arm test
# without the bottle: joints -> 1e15 deg at ~-55 deg). With the AMR anchored anyway, fix the arm base
# directly to the world at the same pose (fixed-base articulation) and deactivate the coupling joint.
ARM_FIX_TO_WORLD = False   # not needed once ROBOT_INERTIA_SCALE is applied (kept as an option)
# ROOT CAUSE of the 6.2 turn blow-up: SO-ARM101-USD.usd authors the link diagonalInertia in kg*m^2
# (asset in meters), but this stage is metersPerUnit=0.01 and PhysX reads it as kg*cm^2 -> inertias
# 1e4 too small (base 1.4e-4). Isaac Sim 5.1 tolerated it; 6.2 diverges at ~-40 deg of Rotation
# (bare-arm test, no bottle: joints -> 1e15 deg). Scaling the authored inertia by 1e4 (session layer):
# bare turn to -105 deg, max lag 0.11 deg, no oscillation (n=360 commands).
ROBOT_INERTIA_SCALE = 1.0e4
ROBOT_INERTIA_SKIP = ("jaw",)   # jaw scaled x1e4 squeezed the 1 g bottle out (GUI 6/10, 4 GRASP_FAIL); unscaled jaw: 7/8
ARM_AMR_JOINT = "/Graph/ArmToAMRJoint"
ARM_WORLD_JOINT = "/World/ArmToWorldAnchor"
USD_JOINTS = ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw"]
CUROBO_JOINTS = ["Rotation", "Pitch", "Elbow", "WristPitch", "WristRoll", "Jaw"]
LIMITS = np.array([[-1.91986, 1.91986], [-1.74533, 1.74533], [-1.74533, 1.57080],
                   [-1.65806, 1.65806], [-2.09440, -1.04720], [-0.17453, 1.74533]])
FPS = 60
PITCH_PREAPPROACH_RAD = math.radians(-60.0)
PITCH_RAMP_STEPS = 90
APPROACH_STEPS = 110           # whole approach, one continuous motion
LIFT_DISTANCE_M = 0.10
DROP_CLEARANCE_M = 0.03
DROP_SETTLE_FRAMES = 15       # bottle clears the jaw; success is judged after the return
# Before releasing, move the held bottle (same EEF orientation) over the KLT centre line
# (short axis) and at least DROP_CENTER_X_MARGIN_CM inside its long-axis ends. The yogurt
# offset changes the arm radius, so after the fixed turn the bottle can hang over the far
# rim (GUI 6.2, offset (-1,-2): 1.8 cm from the wall -> fell outside). None = off.
DROP_CENTER = True
DROP_CENTER_TOL_CM = 0.5            # skip the move if already this close
DROP_CENTER_MAX_CM = 8.0            # never move further than this
DROP_CENTER_X_MARGIN_CM = 8.0
GRIPPER_CLOSE_RAD = -0.15453
# jaw closing: (jaw deg, physics steps to get there). Fast in free air, slow around the bottle
# contact (~16 deg; a fast touch pushes the 1 g bottle away), then build up the squeeze.
GRIPPER_CLOSE_PROFILE = ((20.0, 40), (10.0, 80), (None, 30))     # None = GRIPPER_CLOSE_RAD
GRIPPER_CLOSE_SETTLE_FRAMES = 30
GRIPPER_RELEASE_OPEN_DEG = 5.0
JAW_HOLD_AFTER_ATTACH_DEG = None    # after the weld, hold the jaw this far past its blocked position (None = keep squeezing)
GRIPPER_RELEASE_RAMP_STEPS = 20
GRASP_MIN_JAW_BLOCK_DEG = 5.0
GRASP_CONTACT_WINDOW_FRAMES = 15
RETURN_RAMP_STEPS = 180
RETURN_SETTLE_FRAMES = 60
RETURN_TOL_DEG = 3.0
RETURN_MAX_RETRIES = 2
AMR_TOP_CLIP_M = -0.05
TCP_POS_IN_GRIP_M = np.array([-0.0079, -0.000218, -0.098127], dtype=np.float64)


class Abort(Exception):
    pass


os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
_log_fh = open(LOG_PATH, "w", buffering=1)


_RUN_MSGS = []          # messages of the current/last task run (read by mmr_api.result())


def say(*a):
    msg = "[so101] " + " ".join(str(x) for x in a)
    stamp = time.strftime("%H:%M:%S") + f".{int(time.time() * 10) % 10} "
    print(msg, flush=True)
    _RUN_MSGS.append(msg)
    try:
        _log_fh.write(stamp + msg + "\n")
    except Exception:
        pass


def stage():
    return omni.usd.get_context().get_stage()


# ---------------------------------------------------------------- stepping --
_PHYS = {"n": 0}


def _on_physics_step(dt):
    _PHYS["n"] += 1


async def step(n=1):
    """Advance n PHYSICS steps (counted by a physics-step subscription, so it
    stays correct even if the GUI runs several substeps per frame)."""
    app = omni.kit.app.get_app()
    tl = omni.timeline.get_timeline_interface()
    target = _PHYS["n"] + int(n)
    while _PHYS["n"] < target:
        if not tl.is_playing():
            raise Abort("timeline was stopped/paused by the user")
        await app.next_update_async()


async def ticks(n, speed=None):
    """Yield command indices 1..n, advancing with elapsed physics steps (always ends on n).
    The loop body must await step(1)."""
    speed = MOTION_SPEED if speed is None else speed
    p0, k = _PHYS["n"], 1
    while True:
        yield k
        if k >= n:
            return
        k = min(n, max(k + 1 if speed >= 1 else k, 1 + int((_PHYS["n"] - p0) * speed)))


async def frames(n=1):
    app = omni.kit.app.get_app()
    for _ in range(n):
        await app.next_update_async()


def q_read(art):
    return np.asarray(art.get_joint_positions(joint_names=USD_JOINTS)[0], dtype=float)


def set_targets(art, q):
    art.set_joint_position_targets(np.asarray(q, dtype=np.float32), joint_names=USD_JOINTS)


def clamp(q):
    return np.minimum(np.maximum(q, LIMITS[:, 0] + 0.02), LIMITS[:, 1] - 0.02)


def ok(result):
    return result.success is not None and bool(result.success.item())


def deg_err(a, b):
    return float(np.max(np.abs(np.degrees(np.asarray(a) - np.asarray(b)))))


# ---------------------------------------------------------------- geometry --
def _bbox_world(prim):
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_], useExtentsHint=True)
    box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    return np.asarray(box.GetMin(), float), np.asarray(box.GetMax(), float)


def world_aabb(path):
    mn, mx = _bbox_world(stage().GetPrimAtPath(path))
    return mn, mx, 0.5 * (mn + mx)


def _base_from_world():
    return UsdGeom.XformCache().GetLocalToWorldTransform(stage().GetPrimAtPath(BASE)).GetInverse()


def yogurt_center_base_m():
    mn, mx = _bbox_world(stage().GetPrimAtPath(YOGURT))
    center = 0.5 * (mn + mx)
    top = np.array([center[0], center[1], mx[2]])
    bw = _base_from_world()
    return (np.asarray(bw.Transform(Gf.Vec3d(*center)), float),
            np.asarray(bw.Transform(Gf.Vec3d(*top)), float), mn, mx)


def bbox_in_base_frame_m(path):
    mn, mx = _bbox_world(stage().GetPrimAtPath(path))
    bw = _base_from_world()
    a = np.asarray(bw.Transform(Gf.Vec3d(*mn)), float)
    b = np.asarray(bw.Transform(Gf.Vec3d(*mx)), float)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    return lo, hi, 0.5 * (lo + hi)


def base_aabb_8corners(path):
    prim = stage().GetPrimAtPath(path)
    if not prim.IsValid():
        return None
    mn, mx = _bbox_world(prim)
    if not (np.all(np.isfinite(mn)) and np.all(np.isfinite(mx))):
        return None
    bw = _base_from_world()
    pts = np.array([np.asarray(bw.Transform(Gf.Vec3d(x, y, z)), float)
                    for x in (mn[0], mx[0]) for y in (mn[1], mx[1]) for z in (mn[2], mx[2])])
    return pts.min(axis=0), pts.max(axis=0)


def build_home_obstacles():
    cubs = []
    amr = base_aabb_8corners(AMR_BODY)
    if amr is not None:
        lo, hi = amr
        hi = hi.copy()
        hi[2] = min(hi[2], AMR_TOP_CLIP_M)
        if hi[2] > lo[2]:
            c = (lo + hi) / 2.0
            d = np.abs(hi - lo)
            cubs.append(Cuboid(name="amr", pose=[*map(float, c), 1.0, 0.0, 0.0, 0.0], dims=[*map(float, d)]))
    klt = base_aabb_8corners(SMALL_KLT)
    if klt is not None:
        lo, hi = klt
        c = (lo + hi) / 2.0
        d = np.abs(hi - lo)
        cubs.append(Cuboid(name="klt", pose=[*map(float, c), 1.0, 0.0, 0.0, 0.0], dims=[*map(float, d)]))
    for c in cubs:
        say(f"  home obstacle {c.name}: pose={[round(v, 3) for v in c.pose[:3]]} dims={[round(v, 3) for v in c.dims]}")
    if not cubs:
        cubs = [Cuboid(name="sentinel", pose=[100, 100, -100, 1, 0, 0, 0], dims=[.01, .01, .01])]
    return WorldConfig(cuboid=cubs)


def qrot_xyzw(q, v):
    t = 2.0 * np.cross(q[:3], v)
    return v + q[3] * t + np.cross(q[:3], t)


def time_stretch(pos, factor):
    pos = np.asarray(pos, dtype=float)
    if factor <= 1.0 or len(pos) < 2:
        return pos
    n = max(2, int(round(len(pos) * factor)))
    src = np.linspace(0.0, len(pos) - 1, n)
    i0 = np.floor(src).astype(int)
    i1 = np.minimum(i0 + 1, len(pos) - 1)
    w = (src - i0)[:, None]
    return pos[i0] * (1 - w) + pos[i1] * w


# -------------------------------------------- pre-play session overrides --
def remove_attach_joint():
    st = stage()
    removed = False
    for layer in (st.GetSessionLayer(), st.GetRootLayer()):
        if layer.GetPrimAtPath(ATTACH_JOINT):
            with Usd.EditContext(st, layer):
                st.RemovePrim(ATTACH_JOINT)
            removed = True
    return removed


def apply_preplay_overrides(anchor=True):
    """Everything here MUST run while the timeline is stopped, and is written to
    the SESSION layer only. Each step is idempotent (safe to re-run).
    anchor=True fixes the AMR and the arm base to the world (pick);
    anchor=False leaves the AMR free on its wheels with the arm on it (drive)."""
    st = stage()
    if anchor:
        _amr_drive_mode(False)
    else:
        release_amr()
    with Usd.EditContext(st, st.GetSessionLayer()):
        for pth in DEACTIVATE_PRIMS:
            prim = st.GetPrimAtPath(pth)
            if prim and prim.IsValid():
                prim.SetActive(False)
                say(f"deactivated {pth} (session layer)")
        # contact reports: yogurt + every SO-101 rigid body (turn guard needs all links)
        n = 0
        for prim in Usd.PrimRange(st.GetPrimAtPath(ROBOT)):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(0.0)
                n += 1
        PhysxSchema.PhysxContactReportAPI.Apply(st.GetPrimAtPath(YOGURT)).CreateThresholdAttr().Set(0.0)
        say(f"contact reports on {n} SO-101 bodies + yogurt")
        # anchor the AMR chassis to the world (stops it rocking on its wheels)
        if ANCHOR_AMR and anchor:
            if st.GetPrimAtPath(ANCHOR_JOINT).IsValid():
                st.RemovePrim(ANCHOR_JOINT)
            ch = st.GetPrimAtPath(AMR_BODY + "/chassis_link")
            m = UsdGeom.Xformable(ch).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            t = Gf.Transform(m).GetTranslation()
            w, x, y, z = ANCHOR_QUAT_WXYZ
            nq = math.sqrt(w * w + x * x + y * y + z * z)
            fj = UsdPhysics.FixedJoint.Define(st, ANCHOR_JOINT)
            fj.CreateBody1Rel().SetTargets([ch.GetPath()])
            fj.CreateLocalPos0Attr().Set(Gf.Vec3f(*[float(v) for v in t]))
            fj.CreateLocalRot0Attr().Set(Gf.Quatf(w / nq, x / nq, y / nq, z / nq))
            fj.CreateLocalPos1Attr().Set(Gf.Vec3f(0, 0, 0))
            fj.CreateLocalRot1Attr().Set(Gf.Quatf(1, 0, 0, 0))
            say(f"AMR chassis anchored to world, quat wxyz {np.round(np.array(ANCHOR_QUAT_WXYZ) / nq, 5).tolist()}")
        if ARM_FIX_TO_WORLD and ANCHOR_AMR and anchor and st.GetPrimAtPath(ARM_AMR_JOINT).IsValid():
            cj = UsdPhysics.FixedJoint(st.GetPrimAtPath(ARM_AMR_JOINT))
            # anchor at the base's authored world pose (measured: in 6.2 the anchored chassis stays at its
            # authored pose, so the arm base does too; frames that disagree with the body pose explode)
            bt = Gf.Transform(UsdGeom.Xformable(st.GetPrimAtPath(cj.GetBody1Rel().GetTargets()[0]))
                              .ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
            pos, rot = bt.GetTranslation(), bt.GetRotation().GetQuat().GetNormalized()
            ri = rot.GetImaginary()
            if st.GetPrimAtPath(ARM_WORLD_JOINT).IsValid():
                st.RemovePrim(ARM_WORLD_JOINT)
            aj = UsdPhysics.FixedJoint.Define(st, ARM_WORLD_JOINT)
            aj.CreateBody1Rel().SetTargets([cj.GetBody1Rel().GetTargets()[0]])
            aj.CreateLocalPos0Attr().Set(Gf.Vec3f(*[float(v) for v in pos]))
            aj.CreateLocalRot0Attr().Set(Gf.Quatf(float(rot.GetReal()), float(ri[0]), float(ri[1]), float(ri[2])))
            aj.CreateLocalPos1Attr().Set(Gf.Vec3f(0, 0, 0))
            aj.CreateLocalRot1Attr().Set(Gf.Quatf(1, 0, 0, 0))
            st.GetPrimAtPath(ARM_AMR_JOINT).SetActive(False)
            # the joint also filtered base<->chassis collisions; keep that filter
            b0p, b1p = cj.GetBody0Rel().GetTargets()[0], cj.GetBody1Rel().GetTargets()[0]
            fp = UsdPhysics.FilteredPairsAPI.Apply(st.GetPrimAtPath(b1p)).CreateFilteredPairsRel()
            if b0p not in fp.GetTargets():
                fp.AddTarget(b0p)
            say(f"arm base fixed to world at {np.round(list(pos), 3).tolist()} quat wxyz "
                f"{np.round([rot.GetReal(), *ri], 5).tolist()}; {ARM_AMR_JOINT} deactivated (session layer)")
        if ROBOT_INERTIA_SCALE and ROBOT_INERTIA_SCALE != 1.0:
            sess = st.GetSessionLayer()
            nfix = 0
            for prim in Usd.PrimRange(st.GetPrimAtPath(ROBOT)):
                if not prim.HasAPI(UsdPhysics.MassAPI):
                    continue
                a = UsdPhysics.MassAPI(prim).GetDiagonalInertiaAttr()
                if prim.GetName() in ROBOT_INERTIA_SKIP:
                    a.Clear()   # drop an earlier session override, fall back to the authored value
                    continue
                specs = [sp for sp in a.GetPropertyStack() if sp.layer != sess and sp.default is not None]
                if not specs:
                    continue
                a.Set(Gf.Vec3f(*[float(v) * ROBOT_INERTIA_SCALE for v in specs[0].default]))
                nfix += 1
            say(f"SO-101 link inertia x{ROBOT_INERTIA_SCALE:g} on {nfix} bodies (kg*m^2 authored in a cm stage)")
        # acceleration drive on the selected arm joints (fixes the turn jitter)
        if ARM_ACCEL_DRIVE:
            ks, kd, sel = ARM_ACCEL_DRIVE
            for jn in sel:
                d = UsdPhysics.DriveAPI.Get(st.GetPrimAtPath(ROBOT + "/joints/" + jn), "angular")
                (d.GetTypeAttr() or d.CreateTypeAttr()).Set("acceleration")
                d.GetStiffnessAttr().Set(float(ks))
                d.GetDampingAttr().Set(float(kd))
            say(f"{sel} -> acceleration drive stiffness={ks} damping={kd}")
        # stretch the KLT along its long side to the chassis side length - 2*margin
        if KLT_LENGTH_FIT_AMR_CM is not None:
            kp = st.GetPrimAtPath(SMALL_KLT)
            body = st.GetPrimAtPath(AMR_BODY + "/chassis_link/mesh_012")
            bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])

            def _r(pr):
                bc.Clear()
                r = bc.ComputeWorldBound(pr).ComputeAlignedRange()
                return np.asarray(r.GetMin(), float), np.asarray(r.GetMax(), float)
            cmin, cmax = _r(body)
            kmin, kmax = _r(kp)
            ksz = kmax - kmin
            wax = int(np.argmax(ksz[:2]))
            target = (cmax[wax] - cmin[wax]) - 2 * float(KLT_LENGTH_FIT_AMR_CM)
            ur = kp.GetAttribute("xformOp:scale:unitsResolve").Get()
            lax = int(np.argmax([abs(v) for v in ur])) if ur is not None else 1
            sa = kp.GetAttribute("xformOp:scale")
            sc = list(sa.Get())
            k = target / ksz[wax]
            sc[lax] = float(sc[lax]) * k
            sa.Set(Gf.Vec3f(*sc))
            d = np.zeros(3)
            d[wax] = (cmin[wax] + cmax[wax]) / 2 - (kmin[wax] + kmax[wax]) / 2
            dw = Gf.Vec3d(*d.tolist())
            j = UsdPhysics.FixedJoint(st.GetPrimAtPath(SMALL_KLT + "/FixedJoint"))
            b0 = st.GetPrimAtPath(j.GetBody0Rel().GetTargets()[0])
            inv0 = UsdGeom.Xformable(b0).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()
            invp = UsdGeom.Xformable(kp.GetParent()).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()
            ta = kp.GetAttribute("xformOp:translate")
            tv = ta.Get()
            tn = type(tv)(*(Gf.Vec3d(tv) + invp.TransformDir(dw)))
            # Not in the session layer: PhysX writes the moving pose to the root layer, and a
            # stronger session value would hide it (the box would look left behind when the AMR
            # drives). In memory only, never saved.
            sp = st.GetSessionLayer().GetPrimAtPath(kp.GetPath())
            if sp and "xformOp:translate" in sp.properties:
                kp.RemoveProperty("xformOp:translate")
            with Usd.EditContext(st, st.GetRootLayer()):
                ta.Set(tn)
            kw = UsdGeom.Xformable(kp).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
            j.GetLocalPos0Attr().Set(Gf.Vec3f(inv0.Transform(kw)))     # joint frame = where the box is now
            nmin, nmax = _r(kp)
            say(f"KLT fit-amr: x{k:.3f}, long side {ksz[wax]:.2f} -> {nmax[wax] - nmin[wax]:.2f} (chassis {cmax[wax] - cmin[wax]:.2f}), shift {d[wax]:+.2f}")


def home_q0_from_usd():
    st = stage()
    q = np.zeros(len(USD_JOINTS))
    for i, jn in enumerate(USD_JOINTS):
        a = st.GetPrimAtPath(ROBOT + "/joints/" + jn).GetAttribute("drive:angular:physics:targetPosition")
        q[i] = math.radians(float(a.Get())) if a and a.IsValid() and a.Get() is not None else 0.0
    return q


# ------------------------------------------------------------------ cuRobo --
def get_curobo(q0):
    key = (STAGE_PATH, CFG_PATH, KLT_LENGTH_FIT_AMR_CM)
    cache = getattr(builtins, "_SO101_CUROBO", None)
    if cache is not None and cache["key"] == key and not FORCE_REBUILD_CUROBO:
        say("reusing cached cuRobo MotionGen")
        return cache
    say("building cuRobo MotionGen x2 (GUI freezes ~20-40 s during warmup)...")
    t0 = time.perf_counter()
    ta = TensorDeviceType(device=torch.device("cuda:0"), dtype=torch.float32)
    rcfg = load_yaml(CFG_PATH)["robot_cfg"]
    kin = rcfg["kinematics"]      # a relative urdf_path is relative to the yml
    kin["urdf_path"] = os.path.join(os.path.dirname(CFG_PATH), kin["urdf_path"])
    kw = dict(interpolation_dt=1 / FPS, num_ik_seeds=64, num_trajopt_seeds=8,
              self_collision_check=False, project_pose_to_goal_frame=False)
    mg = MotionGen(MotionGenConfig.load_from_robot_config(
        rcfg, WorldConfig(cuboid=[Cuboid(name="sentinel", pose=[100, 100, -100, 1, 0, 0, 0], dims=[.01, .01, .01])]), ta, **kw))
    mg.warmup()
    mg_home = MotionGen(MotionGenConfig.load_from_robot_config(rcfg, build_home_obstacles(), ta, **kw))
    mg_home.warmup()
    lim = mg.kinematics.kinematics_config.joint_limits.position.detach().cpu().numpy()
    cache = dict(key=key, ta=ta, mg=mg, mg_home=mg_home, lim=lim)
    builtins._SO101_CUROBO = cache
    say(f"cuRobo ready in {time.perf_counter() - t0:.1f} s")
    return cache


def home_ee(cu, q0):
    ee = cu["mg"].compute_kinematics(JointState.from_position(cu["ta"].to_device([q0.tolist()]), joint_names=CUROBO_JOINTS)).ee_pose
    return ee.position.view(-1).detach().cpu().numpy(), ee.quaternion.view(-1).detach().cpu().numpy()


def fk_pos(cu, q):
    js = JointState.from_position(cu["ta"].to_device([np.asarray(q, float).tolist()]), joint_names=CUROBO_JOINTS)
    return cu["mg"].compute_kinematics(js).ee_pose


# ---------------------------------------------------------------- contacts --
def subscribe_contacts():
    contacts = set()

    def on_contact(headers, data):
        for h in headers:
            a0 = str(PhysicsSchemaTools.intToSdfPath(h.actor0))
            a1 = str(PhysicsSchemaTools.intToSdfPath(h.actor1))
            if (a0.startswith(ROBOT) and a1.startswith(AMR_BODY)) or (a1.startswith(ROBOT) and a0.startswith(AMR_BODY)):
                contacts.add("amr_arm")
            # diagnostics: anything else the yogurt or the arm touches (shown in the turn trace)
            for x, y in ((a0, a1), (a1, a0)):
                if x.startswith(YOGURT) and not (y.startswith(ROBOT) or y.startswith(YOGURT)):
                    contacts.add("y~" + "/".join(y.split("/")[:3]))
                if x.startswith(ROBOT) and not (y.startswith(ROBOT) or y.startswith(YOGURT)):
                    contacts.add("r~" + "/".join(y.split("/")[:3]))
            if a0.startswith(YOGURT):
                other = a1
            elif a1.startswith(YOGURT):
                other = a0
            else:
                continue
            if other.startswith(GRIPPER_LINK):
                contacts.add("fixed")
            if other.startswith(MOVING_JAW_LINK):
                contacts.add("moving")
            elif other.startswith(AMR_BODY):
                contacts.add("amr")
    sub = get_physx_simulation_interface().subscribe_contact_report_events(on_contact)
    return contacts, sub


# ----------------------------------------------------------------- phases --
async def reinit_articulation(art):
    if not hasattr(art, "_physics_view"):
        art._physics_view = None
    art.initialize()
    for _ in range(10):
        if art.is_physics_handle_valid:
            return
        await step(5)
        if not hasattr(art, "_physics_view"):
            art._physics_view = None
        art.initialize()


async def go_home_direct(art, q0, label):
    """Hold the home targets until the readback converges (used at start)."""
    set_targets(art, q0)
    err = None
    for i in range(60):
        await step(10)
        err = deg_err(q_read(art), q0)
        if err < HOME_TOL_DEG:
            break
    say(f"{label}: at HOME after {(i + 1) * 10} steps, max |err| {err:.2f} deg")
    return err


async def reset_yogurt(ctx):
    rng = np.random.default_rng(SEED)
    tgt = ctx["yg_pos0"].copy()
    jit = np.zeros(2)
    if YOGURT_JITTER_M > 0:
        r = YOGURT_JITTER_M * 100.0 * math.sqrt(rng.uniform())
        ang = rng.uniform(-0.5 * math.pi, 0.5 * math.pi)
        jit = np.array([r * math.cos(ang), r * math.sin(ang)])
    tgt[:2] += jit
    ob = YOGURT_OFFSET_BASE_M
    if any(abs(v) > 0 for v in ob):
        dvec = UsdGeom.XformCache().GetLocalToWorldTransform(stage().GetPrimAtPath(BASE)).TransformDir(Gf.Vec3d(ob[0], ob[1], 0.0))
        dvec = np.asarray(dvec, float)
        dvec = dvec / max(np.linalg.norm(dvec[:2]), 1e-9) * math.hypot(*ob) * 100.0
        tgt[:2] += dvec[:2]
    ctx["yg"].set_world_poses(tgt.reshape(1, 3), ctx["yg_quat0"].reshape(1, 4))
    try:
        ctx["yg"].set_velocities(np.zeros((1, 6)))
    except Exception:
        pass
    await step(45)
    yc, _, _, _ = yogurt_center_base_m()
    say(f"yogurt reset: world target {np.round(tgt, 2).tolist()} (jitter XY {np.round(jit, 2).tolist()} world units), center in base m {np.round(yc, 4).tolist()}")


def retime(rows, n):
    """Same joint path in n steps with one smooth start and stop (no stops at the leg joints)."""
    rows = np.asarray(rows, float)
    d = np.concatenate([[0.0], np.cumsum(np.max(np.abs(np.diff(rows, axis=0)), axis=1))])
    keep = np.concatenate([[True], np.diff(d) > 1e-7])
    a = np.linspace(0.0, 1.0, n)
    u = a * a * (3.0 - 2.0 * a) * d[-1]
    return np.stack([np.interp(u, d[keep], rows[keep, j]) for j in range(rows.shape[1])], axis=1)


async def execute_traj(art, rows, idx, hold_jaw=None, jaw_value=None):
    jaw_j = USD_JOINTS.index("Jaw")
    async for k in ticks(len(rows)):
        row = rows[k - 1]
        qcmd = clamp(np.asarray([row[i] for i in idx], dtype=float))
        if hold_jaw is not None:
            qcmd[jaw_j] = hold_jaw
        if jaw_value is not None:
            qcmd[jaw_j] = jaw_value
        set_targets(art, qcmd)
        await step(1)


def traj_rows(result):
    traj = result.get_interpolated_plan()

    def canon(n):
        return n.replace("_", "").lower()
    ti = {canon(n): i for i, n in enumerate(traj.joint_names)}
    return traj.position.detach().cpu().numpy(), [ti[canon(n)] for n in USD_JOINTS]


async def run_demo(ctx, contacts):
    """Returns (success, attached). Ported 1:1 from multirun run_demo (no recording)."""
    art, q0, cu = ctx["art"], ctx["q0"], ctx["cu"]
    mg, ta, lim = cu["mg"], cu["ta"], cu["lim"]
    st = stage()
    pitch_i = USD_JOINTS.index("Pitch")
    jaw_i = USD_JOINTS.index("Jaw")
    rot_i = USD_JOINTS.index("Rotation")

    # 1) Pitch -> -60 deg
    q_s = q_read(art)
    if not np.all(np.isfinite(q_s)):
        q_s = q0.copy()
    q_g = q0.copy()
    q_g[pitch_i] = np.clip(PITCH_PREAPPROACH_RAD, LIMITS[pitch_i, 0] + 0.02, LIMITS[pitch_i, 1] - 0.02)

    # plan approach and lift now, while the arm rests at HOME, so it never stops to think later
    yc0, ytop, _, _ = yogurt_center_base_m()
    tcp_goal = ytop.copy()
    tcp_goal[2] -= TCP_DESCEND_M
    grip_q = np.array([0.0, 0.0, 0.0, 1.0])
    fixed_quat_wxyz = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    req_p = tcp_goal - qrot_xyzw(grip_q, TCP_POS_IN_GRIP_M)
    req_p[0] += 0.003
    req_p[2] -= 0.005
    plan_cfg = MotionGenPlanConfig(max_attempts=48, enable_graph=True, enable_opt=True)
    t_plan = time.perf_counter()

    def plan_to(q_from, pos):
        """cuRobo plan from joints q_from to EEF position pos (gripper down); rows in USD joint order or None."""
        ql = np.clip(q_from, lim[0] + 1e-4, lim[1] - 1e-4)
        start = JointState.from_position(ta.to_device([ql.tolist()]), joint_names=CUROBO_JOINTS)
        goal = Pose(position=ta.to_device([np.asarray(pos).tolist()]), quaternion=ta.to_device([fixed_quat_wxyz.tolist()]))
        res = mg.plan_single(start, goal, plan_cfg)
        if not ok(res):
            say(f"  plan status {res.status}")
            return None
        rows, idx = traj_rows(res)
        return np.asarray(rows)[:, idx]

    p_start = fk_pos(cu, q_g).position.view(-1).detach().cpu().numpy()
    legs, q_from = [], q_g
    for leg, frac in enumerate([0.25, 0.5, 0.75, 1.0], start=1):
        r = plan_to(q_from, p_start + frac * (req_p - p_start))
        if r is None:
            say(f"  leg {leg} plan FAILED")
            return False, False
        legs.append(r)
        q_from = r[-1]
    approach = retime(np.concatenate(legs), APPROACH_STEPS)
    y_lo, _, _ = bbox_in_base_frame_m(YOGURT)
    _, k_hi, _ = bbox_in_base_frame_m(SMALL_KLT)
    lift_d = max(LIFT_DISTANCE_M, float(k_hi[2] + DROP_CLEARANCE_M - y_lo[2]))
    lift = plan_to(q_from, fk_pos(cu, q_from).position.view(-1).detach().cpu().numpy() + np.array([0.0, 0.0, lift_d]))
    if lift is None:
        say("  lift plan FAILED")
        return False, False
    say(f"planned approach + lift in {time.perf_counter() - t_plan:.1f} s")

    say("phase 1: Pitch -> -60 deg")
    async for k in ticks(PITCH_RAMP_STEPS):
        a = k / PITCH_RAMP_STEPS
        a = a * a * (3.0 - 2.0 * a)
        set_targets(art, q_s * (1 - a) + q_g * a)
        await step(1)

    # 2) approach to the TCP goal below the cap top (one continuous motion)
    say(f"phase 2: approach, cap top base m {np.round(ytop, 4).tolist()}, TCP goal {np.round(tcp_goal, 4).tolist()}")
    await execute_traj(art, approach, range(6))
    await step(10)
    pf = fk_pos(cu, q_read(art)).position.view(-1).detach().cpu().numpy()
    final_tcp = pf + qrot_xyzw(grip_q, TCP_POS_IN_GRIP_M)
    say(f"  EEF target err {1000 * np.linalg.norm(pf - req_p):.1f} mm, TCP err {1000 * np.linalg.norm(final_tcp - tcp_goal):.1f} mm")

    yc1 = yogurt_center_base_m()[0]
    say(f"  bottle moved during approach {1000 * np.linalg.norm((yc1 - yc0)[:2]):.1f} mm (xy), d={np.round(1000 * (yc1 - yc0), 1).tolist()} mm")

    # 3) close the jaw + grasp check
    q_cs = q_read(art)
    q_cg = q_cs.copy()
    q_cg[jaw_i] = np.clip(GRIPPER_CLOSE_RAD, LIMITS[jaw_i, 0] + 0.02, LIMITS[jaw_i, 1] - 0.02)
    say("phase 3: close jaw")
    q_cmd = q_cs.copy()
    for deg, n in GRIPPER_CLOSE_PROFILE:
        j0 = float(q_cmd[jaw_i])
        j1 = float(q_cg[jaw_i]) if deg is None else max(min(math.radians(deg), j0), float(q_cg[jaw_i]))
        async for k in ticks(n):
            q_cmd[jaw_i] = j0 + (j1 - j0) * k / n
            set_targets(art, q_cmd)
            await step(1)
    await step(max(0, GRIPPER_CLOSE_SETTLE_FRAMES - GRASP_CONTACT_WINDOW_FRAMES))
    contacts.discard("fixed")
    contacts.discard("moving")
    await step(GRASP_CONTACT_WINDOW_FRAMES)
    q_closed = q_read(art)
    yc2 = yogurt_center_base_m()[0]
    say(f"  bottle moved during close {1000 * np.linalg.norm((yc2 - yc1)[:2]):.1f} mm (xy), d={np.round(1000 * (yc2 - yc1), 1).tolist()} mm")
    jaw_hold = float(q_cg[jaw_i])
    block = math.degrees(q_closed[jaw_i] - q_cg[jaw_i])
    both = {"fixed", "moving"}.issubset(contacts)
    say(f"  grasp check: jaw blocked {block:.2f} deg (need >= {GRASP_MIN_JAW_BLOCK_DEG}), both jaws in contact: {both}")
    if block < GRASP_MIN_JAW_BLOCK_DEG or not both:
        say("GRASP_FAIL -> abort task (no attach/lift)")
        return False, False

    # 4) weld the bottle to the fixed jaw at its current relative pose
    yp, jp = st.GetPrimAtPath(YOGURT), st.GetPrimAtPath(GRIPPER_LINK)
    yw = UsdGeom.Xformable(yp).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    jw = UsdGeom.Xformable(jp).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    rel = yw * jw.GetInverse()
    rp, rq = rel.ExtractTranslation(), rel.ExtractRotationQuat()
    remove_attach_joint()
    with Usd.EditContext(st, st.GetSessionLayer()):
        j = UsdPhysics.FixedJoint.Define(st, ATTACH_JOINT)
        j.CreateBody0Rel().SetTargets([yp.GetPath()])
        j.CreateBody1Rel().SetTargets([jp.GetPath()])
        j.CreateLocalPos0Attr().Set(Gf.Vec3f(0, 0, 0))
        j.CreateLocalRot0Attr().Set(Gf.Quatf(1, 0, 0, 0))
        qi = rq.GetImaginary()
        j.CreateLocalPos1Attr().Set(Gf.Vec3f(rp[0], rp[1], rp[2]))
        j.CreateLocalRot1Attr().Set(Gf.Quatf(rq.GetReal(), qi[0], qi[1], qi[2]))
    say("phase 4: bottle attached to fixed jaw")
    # bottle is welded now: stop squeezing it. Holding the jaw at the closing target (~24 deg inside the
    # bottle) fights the weld; in Isaac Sim 6.2 that drove a divergent arm oscillation during the turn.
    if JAW_HOLD_AFTER_ATTACH_DEG is not None:
        jaw_hold = float(q_closed[jaw_i]) - math.radians(JAW_HOLD_AFTER_ATTACH_DEG)
        say(f"  jaw hold after attach: {math.degrees(jaw_hold):.2f} deg (physical {math.degrees(q_closed[jaw_i]):.2f} - {JAW_HOLD_AFTER_ATTACH_DEG})")
    await step(5)

    # 5) lift so the bottle bottom clears the KLT rim
    klt_min_w, klt_max_w, _ = world_aabb(SMALL_KLT)
    ctx["klt_aabb"] = (klt_min_w, klt_max_w)
    say(f"phase 5: lift {lift_d * 100:.1f} cm")
    await execute_traj(art, lift, range(6), hold_jaw=jaw_hold)
    await step(10)
    q_lift = q_read(art)

    # 6) turn Rotation to TURN_DEG (guarded)
    cur = float(q_lift[rot_i])
    tgt = math.radians(TURN_DEG)
    contacts.discard("amr")
    contacts.discard("amr_arm")
    for c in [c for c in contacts if "~" in c]:
        contacts.discard(c)
    say(f"  KLT world AABB min {np.round(klt_min_w, 2).tolist()} max {np.round(klt_max_w, 2).tolist()}")
    say(f"phase 6: turn Rotation {math.degrees(cur):.1f} -> {TURN_DEG:.1f} deg over {TURN_STEPS} steps")
    qcmd = q_lift.copy()
    sgn = 1.0 if tgt >= cur else -1.0
    hist_cmd, hist_q = [cur], [cur]
    max_lag, max_lag_k = 0.0, 0
    phys0, t_wall0 = _PHYS["n"], time.perf_counter()
    trace = []   # per command: k, physics step, cmd deg, q deg, lag deg, contacts, bottle world xyz
    async for k in ticks(TURN_STEPS):
        a = k / TURN_STEPS
        if TURN_SMOOTH:
            a = a * a * (3.0 - 2.0 * a)
        qcmd[rot_i] = cur * (1 - a) + tgt * a
        qcmd[jaw_i] = jaw_hold
        set_targets(art, qcmd)
        await step(1)
        if TURN_GUARD:
            qg = q_read(art)
            lag = math.degrees((qcmd[rot_i] - qg[rot_i]) * sgn)
            hist_cmd.append(float(qcmd[rot_i])); hist_q.append(float(qg[rot_i]))
            _, _, _yc = world_aabb(YOGURT)
            trace.append((k, _PHYS["n"] - phys0, math.degrees(qcmd[rot_i]), math.degrees(qg[rot_i]), lag,
                          "|".join(sorted(contacts)), *np.round(_yc, 2).tolist(),
                          *[round(math.degrees(v), 3) for v in qg]))
            if lag > max_lag:
                max_lag, max_lag_k = lag, k
            # stall = large lag AND the joint has (nearly) stopped following the command;
            # a pure lag threshold false-triggers at peak smoothstep speed.
            stalled = False
            if len(hist_q) > TURN_GUARD_STALL_WIN:
                d_cmd = (hist_cmd[-1] - hist_cmd[-1 - TURN_GUARD_STALL_WIN]) * sgn
                d_q = (hist_q[-1] - hist_q[-1 - TURN_GUARD_STALL_WIN]) * sgn
                stalled = d_cmd > 1e-4 and d_q < TURN_GUARD_STALL_RATIO * d_cmd
            why = None
            if "amr" in contacts:
                why = "bottle-AMR contact"
            elif "amr_arm" in contacts:
                why = "arm-AMR contact"
            elif not np.isfinite(qg[rot_i]) or (lag > TURN_GUARD_LAG_DEG and stalled):
                why = f"Rotation stall (lag {lag:.1f} deg)"
            if why:
                hold = qg[rot_i] - sgn * math.radians(TURN_GUARD_BACKOFF_DEG) if np.isfinite(qg[rot_i]) else cur
                qcmd[rot_i] = hold
                set_targets(art, qcmd)
                say(f"  turn guard: {why} at k={k}, holding Rotation at {math.degrees(hold):.1f} deg")
                break
        elif "amr" in contacts:
            say(f"  bottle touched AMR at {math.degrees(qcmd[rot_i]):.1f} deg, stop turn")
            break
    if TURN_GUARD:
        say(f"  turn max lag {max_lag:.1f} deg at k={max_lag_k}")
    if trace:
        with open(TURN_TRACE_PATH, "w") as f:
            f.write("k,phys,cmd_deg,q_deg,lag_deg,contacts,bx,by,bz," + ",".join(f"j{i}" for i in range(len(trace[0]) - 9)) + "\n")
            for r in trace:
                f.write(",".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + "\n")
        say(f"  turn trace -> {TURN_TRACE_PATH}")
    say(f"  turn used {_PHYS['n'] - phys0} physics steps for {k} commands "
        f"({(_PHYS['n'] - phys0) / max(k, 1):.2f} steps/cmd), {time.perf_counter() - t_wall0:.1f} s wall")
    await step(6)
    q_above = q_read(art)
    say(f"  Rotation readback {math.degrees(q_above[rot_i]):.1f} deg")
    if DROP_CENTER:
        q_above = await center_over_klt(art, cu, contacts, q_above, jaw_hold, klt_min_w, klt_max_w)

    # 7) detach + open the jaw a little -> drop into the KLT
    remove_attach_joint()
    await reinit_articulation(art)
    jaw_phys = float(q_above[jaw_i]) if np.isfinite(q_above[jaw_i]) else jaw_hold
    rel_jaw = np.clip(jaw_phys + math.radians(GRIPPER_RELEASE_OPEN_DEG), LIMITS[jaw_i, 0] + 0.02, LIMITS[jaw_i, 1] - 0.02)
    say("phase 7: release")
    async for k in ticks(GRIPPER_RELEASE_RAMP_STEPS):
        a = k / GRIPPER_RELEASE_RAMP_STEPS
        qc = q_above.copy()
        qc[jaw_i] = jaw_phys * (1 - a) + rel_jaw * a
        set_targets(art, qc)
        await step(1)
    await step(DROP_SETTLE_FRAMES)
    return True, False          # released; judge_drop() scores it once the arm is home


def judge_drop(ctx):
    klt_min_w, klt_max_w = ctx["klt_aabb"]
    ymin, _, yc = world_aabb(YOGURT)
    inside = bool(klt_min_w[0] <= yc[0] <= klt_max_w[0] and klt_min_w[1] <= yc[1] <= klt_max_w[1])
    success = inside and bool(ymin[2] < klt_max_w[2])
    say(f"  bottle center world {np.round(yc, 2).tolist()}, inside KLT XY {inside}, below rim {ymin[2] < klt_max_w[2]} -> success {success}")
    return success


def fk_np(cu, q):
    """EEF position (m) and rotation matrix in the base frame."""
    ee = fk_pos(cu, q)
    w, x, y, z = ee.quaternion.view(-1).detach().cpu().numpy().astype(float)
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return ee.position.view(-1).detach().cpu().numpy().astype(float), R


def solve_bottle_shift(cu, q, b, db, soft_axis):
    """Joints that move the held bottle (base point b) by db, keeping its height and tilt.
    Yaw stays free: the arm has 5 joints, so a shift with a fixed full orientation has no solution.
    The error along the unit vector soft_axis (KLT long axis) barely counts: Rotation is ~4 deg from
    its limit after the turn, so both directions together are often out of reach.
    Returns joints, bottle error vector (base m), tilt (deg)."""
    p, R0 = fk_np(cu, q)
    b_e, up0, tgt = R0.T @ (b - p), R0[2].copy(), b + db
    W = np.eye(3) - 0.95 * np.outer(soft_axis, soft_axis)

    def res(qq):
        p, R = fk_np(cu, qq)
        return np.concatenate([W @ (p + R @ b_e - tgt), 0.1 * (R[2] - up0)])
    x = np.array(q, float)
    for _ in range(20):
        r = res(x)
        J = np.zeros((6, 5))
        for i in range(5):
            d = x.copy()
            d[i] += 1e-3
            J[:, i] = (res(d) - r) / 1e-3
        dq = np.linalg.solve(J.T @ J + 1e-6 * np.eye(5), -J.T @ r)
        x[:5] = np.clip(x[:5] + np.clip(dq, -0.2, 0.2), LIMITS[:5, 0] + 0.02, LIMITS[:5, 1] - 0.02)
    p, R = fk_np(cu, x)
    return x, p + R @ b_e - tgt, math.degrees(float(np.linalg.norm(R[2] - up0)))


async def center_over_klt(art, cu, contacts, q_now, jaw_hold, klt_min_w, klt_max_w):
    """Horizontal move that puts the held bottle over the KLT centre line. Returns the joint state
    to release from (unchanged if skipped or unreachable)."""
    _, _, yc = world_aabb(YOGURT)
    lo_x = klt_min_w[0] + DROP_CENTER_X_MARGIN_CM
    hi_x = klt_max_w[0] - DROP_CENTER_X_MARGIN_CM
    tgt_x = float(np.clip(yc[0], lo_x, hi_x)) if lo_x < hi_x else float(0.5 * (klt_min_w[0] + klt_max_w[0]))
    tgt_y = float(0.5 * (klt_min_w[1] + klt_max_w[1]))
    dw = np.array([tgt_x - yc[0], tgt_y - yc[1], 0.0])
    dist = float(np.linalg.norm(dw))
    say(f"  drop centring: bottle world {np.round(yc, 2).tolist()}, target xy [{tgt_x:.2f}, {tgt_y:.2f}], move {dist:.2f} cm")
    if dist < DROP_CENTER_TOL_CM:
        return q_now
    if dist > DROP_CENTER_MAX_CM:
        dw *= DROP_CENTER_MAX_CM / dist
        say(f"  drop centring: move capped at {DROP_CENTER_MAX_CM} cm")
    bw = _base_from_world()
    db = np.asarray(bw.TransformDir(Gf.Vec3d(*[float(v) for v in dw])), float)   # world cm -> base m
    soft = np.asarray(bw.TransformDir(Gf.Vec3d(1, 0, 0)), float)
    soft /= np.linalg.norm(soft)                                                  # KLT long axis = world X
    q_goal, e_b, e_deg = solve_bottle_shift(cu, q_now, np.asarray(bw.Transform(Gf.Vec3d(*[float(v) for v in yc])), float), db, soft)
    e_w = np.asarray(bw.GetInverse().TransformDir(Gf.Vec3d(*e_b.tolist())), float)  # base m -> world cm
    end_x = yc[0] + dw[0] + e_w[0]
    say(f"  drop centring: expected bottle error cm {np.round(e_w, 2).tolist()}, tilt {e_deg:.1f} deg, joint move deg {np.round(np.degrees(q_goal - q_now), 1).tolist()}")
    if abs(e_w[1]) > 1.0 or abs(e_w[2]) > 1.0 or e_deg > 10.0 or not (klt_min_w[0] + 4.0 <= end_x <= klt_max_w[0] - 3.5):
        say("  drop centring: not reachable, releasing where it is")
        return q_now
    n = max(30, int(np.degrees(np.max(np.abs(q_goal - q_now)[:5])) / 0.3))
    async for k in ticks(n):
        a = k / n
        a = a * a * (3.0 - 2.0 * a)
        qc = q_now * (1 - a) + q_goal * a
        qc[USD_JOINTS.index("Jaw")] = jaw_hold
        set_targets(art, qc)
        await step(1)
        if "amr" in contacts or "amr_arm" in contacts:
            say(f"  drop centring: contact with the AMR at {100 * a:.0f} %, releasing here")
            break
    await step(6)
    _, _, yc2 = world_aabb(YOGURT)
    say(f"  drop centring: done, bottle world {np.round(yc2, 2).tolist()}")
    return q_read(art)


async def return_home(ctx):
    art, q0, cu = ctx["art"], ctx["q0"], ctx["cu"]
    try:
        q_s = q_read(art)
    except Exception:
        await reinit_articulation(art)
        q_s = q_read(art)
    if not np.all(np.isfinite(q_s)) or np.any(q_s < LIMITS[:, 0] - 0.5) or np.any(q_s > LIMITS[:, 1] + 0.5):
        say("return: readback invalid, commanding HOME directly")
        q_s = q0.copy()
    jaw_j = USD_JOINTS.index("Jaw")
    done = False
    try:
        ta, lim = cu["ta"], cu["lim"]
        start = JointState.from_position(ta.to_device([np.clip(q_s, lim[0] + 1e-4, lim[1] - 1e-4).tolist()]), joint_names=CUROBO_JOINTS)
        goal = Pose(position=ta.to_device([ctx["home_pos"].tolist()]), quaternion=ta.to_device([ctx["home_quat"].tolist()]))
        res = cu["mg_home"].plan_single(start, goal, MotionGenPlanConfig(max_attempts=24, enable_graph=True, enable_opt=True))
        if ok(res):
            rows, idx = traj_rows(res)
            rows = time_stretch(rows, RETURN_SLOW)
            say(f"return: collision-free cuRobo plan, {len(rows)} steps (x{RETURN_SLOW:g} slow)")
            await execute_traj(art, rows, idx, jaw_value=q0[jaw_j])
            done = True
        else:
            say(f"return: home plan failed ({res.status}), using 2-stage joint ramp")
    except Abort:
        raise
    except Exception as e:
        say(f"return: planning error ({e}), using 2-stage joint ramp")
    if not done:
        rot_i = USD_JOINTS.index("Rotation")
        q_fold = q0.copy()
        q_fold[rot_i] = q_s[rot_i]
        async for k in ticks(RETURN_RAMP_STEPS):
            a = k / RETURN_RAMP_STEPS
            set_targets(art, q_s * (1 - a) + q_fold * a)
            await step(1)
        await step(RETURN_SETTLE_FRAMES // 2)
        async for k in ticks(RETURN_RAMP_STEPS):
            a = k / RETURN_RAMP_STEPS
            set_targets(art, q_fold * (1 - a) + q0 * a)
            await step(1)
        await step(RETURN_SETTLE_FRAMES)
    # the cuRobo plan ends at the home EEF POSE; finish on the exact HOME joints
    for attempt in range(RETURN_MAX_RETRIES + 1):
        set_targets(art, q0)
        for _ in range(RETURN_SETTLE_FRAMES // 5):
            await step(5)
            err = deg_err(q_read(art), q0)
            if err <= HOME_TOL_DEG:
                break
        if err <= HOME_TOL_DEG or (attempt == RETURN_MAX_RETRIES):
            break
    say(f"END: SO-101 at HOME, max |err| {err:.2f} deg" + ("" if err <= RETURN_TOL_DEG else "  (WARNING: above tolerance)"))
    return err


# -------------------------------------------------------------------- main --
async def ensure_stage():
    ctx_usd = omni.usd.get_context()
    cur_url = ""
    if ctx_usd.get_stage() is not None:
        cur_url = ctx_usd.get_stage().GetRootLayer().realPath or ""
    if os.path.normpath(cur_url) != os.path.normpath(STAGE_PATH):
        say(f"opening {STAGE_PATH}")
        await ctx_usd.open_stage_async(STAGE_PATH)
        await frames(10)


async def main():
    t0 = time.perf_counter()
    tl = omni.timeline.get_timeline_interface()
    ctx_usd = omni.usd.get_context()
    psub = None
    csub = None
    ctx = {}
    success = False
    try:
        tl.stop()
        await frames(3)
        await ensure_stage()
        if remove_attach_joint():
            say("removed a stale attach joint from an earlier run")
        builtins._MMR_DRIVE_READY = False    # the anchors below must be released before the next drive
        apply_preplay_overrides()
        q0 = home_q0_from_usd()
        say(f"HOME q0 (USD drive targets) deg {np.round(np.degrees(q0), 2).tolist()}")
        cu = get_curobo(q0)
        hp, hq = home_ee(cu, q0)
        ctx.update(q0=q0, cu=cu, home_pos=hp, home_quat=hq)

        psub = get_physx_interface().subscribe_physics_step_events(_on_physics_step)
        tl.play()
        await frames(2)
        await step(30)
        art = Articulation(prim_paths_expr=ROBOT, name="so101_script_editor")
        art.initialize()
        for _ in range(20):
            if art.is_physics_handle_valid:
                break
            await step(10)
            art.initialize()
        if not art.is_physics_handle_valid:
            raise RuntimeError("SO-101 articulation physics handle invalid")
        ctx["art"] = art
        err = await go_home_direct(art, q0, "START")
        if err > 2.0:
            raise RuntimeError(f"arm did not reach HOME (max err {err:.2f} deg)")

        yg = RigidPrim(prim_paths_expr=YOGURT, name="so101_yogurt_rb")
        try:
            yg.initialize()
        except Exception as e:
            say("yogurt RigidPrim.initialize:", e)
        p0, r0 = yg.get_world_poses()
        ctx.update(yg=yg, yg_pos0=np.asarray(p0, float).reshape(-1)[:3].copy(),
                   yg_quat0=np.asarray(r0, float).reshape(-1)[:4].copy())
        contacts, csub = subscribe_contacts()
        await reset_yogurt(ctx)

        released, attached = await run_demo(ctx, contacts)
        if attached and remove_attach_joint():
            say("task aborted while holding the bottle: detached it before returning")
            await reinit_articulation(art)
        await return_home(ctx)
        if released:
            success = judge_drop(ctx)
    except asyncio.CancelledError:
        say("cancelled")
        raise
    except Abort as e:
        say(f"ABORT: {e}")
    except Exception:
        import traceback
        say("ERROR:\n" + traceback.format_exc())
    finally:
        csub = None
        psub = None
        say(f"RESULT success={success}  ({time.perf_counter() - t0:.1f} s wall)")
        if STOP_TIMELINE_AT_END:
            tl.stop()
    return success


# ====================================================== yogurt placement ===
# The yogurt's xformOp:translate is in METERS under /root (x100 scale). The
# offset is expressed in the SO-101 BASE frame (horizontal only, Z unchanged),
# relative to the yogurt's ORIGINAL pose (captured the first time per stage).
# Allowed yogurt offset (base frame, cm). From the 2026-12-17 headless 5x5 sweep:
# outside |X|>2 the grasp misses, at Y>=+2 the bottle/arm hits the AMR while turning.
# Y=-4 drops onto/over the KLT rim (verify 1: 0 of 8 bottles flat inside). Verify 2
# (X[-2,0] x Y[-2,0], 20 runs): 18/20, both failures = bottle tipped over while closing at (-2,-2).
OFFSET_X_RANGE_CM = (-2.0, 0.0)
OFFSET_Y_RANGE_CM = (-2.0, 0.0)


def _clamp_offset(dx, dy):
    return (min(max(dx, OFFSET_X_RANGE_CM[0]), OFFSET_X_RANGE_CM[1]),
            min(max(dy, OFFSET_Y_RANGE_CM[0]), OFFSET_Y_RANGE_CM[1]))


def _yg_translate_attr():
    return stage().GetPrimAtPath(YOGURT).GetAttribute("xformOp:translate")


def _yg_original():
    """Original yogurt translate for the current stage (cached per stage id)."""
    sid = omni.usd.get_context().get_stage_id()
    cache = getattr(builtins, "_SO101_YG_ORIG", None)
    if cache is None or cache.get("sid") != sid:
        cache = {"sid": sid, "t": Gf.Vec3d(_yg_translate_attr().Get())}
        builtins._SO101_YG_ORIG = cache
    return cache["t"]


def _xf(path):
    return UsdGeom.XformCache().GetLocalToWorldTransform(stage().GetPrimAtPath(path))


def yogurt_offset_base_cm():
    """Current yogurt offset from its original pose, SO-101 base frame (cm)."""
    d_local = Gf.Vec3d(_yg_translate_attr().Get()) - _yg_original()
    d_world = _xf("/root").TransformDir(d_local)
    d_base = _xf(BASE).GetInverse().TransformDir(d_world)   # meters
    return float(d_base[0]) * 100.0, float(d_base[1]) * 100.0


def set_yogurt_offset_base_cm(dx_cm, dy_cm):
    """Move the yogurt (timeline must be stopped) to original + (dx, dy) in the
    base frame. Writes the current edit target in memory only (not saved).
    The offset is clamped to OFFSET_X/Y_RANGE_CM."""
    dx_cm, dy_cm = _clamp_offset(dx_cm, dy_cm)
    d_world = _xf(BASE).TransformDir(Gf.Vec3d(dx_cm / 100.0, dy_cm / 100.0, 0.0))
    d_world = Gf.Vec3d(d_world[0], d_world[1], 0.0)            # keep the table height
    d_local = _xf("/root").GetInverse().TransformDir(d_world)
    _yg_translate_attr().Set(_yg_original() + d_local)


def drive_running():
    t = getattr(builtins, "_MMR_DRIVE_TASK", None)
    return t is not None and not t.done()


def task_running():
    """True while a pick or a drive is in progress."""
    t = getattr(builtins, "_SO101_TASK", None)
    return (t is not None and not t.done()) or drive_running()


def start_task():
    if task_running():
        say("a task is already running")
        return None
    builtins._MMR_RUN_ID = int(getattr(builtins, "_MMR_RUN_ID", 0)) + 1
    _RUN_MSGS.clear()
    t = asyncio.ensure_future(main())
    builtins._SO101_TASK = t
    return t


def stop_task():
    for name in ("_SO101_TASK", "_MMR_DRIVE_TASK"):
        t = getattr(builtins, name, None)
        if t is not None and not t.done():
            t.cancel()


# ================================================================ AMR drive ===
# The AMR is driven through its own action graph: we write linearVelocity and
# angularVelocity of the DifferentialController node, which feeds the
# ArticulationController node of the two drive wheels (joint_L, joint_R).
AMR_CHASSIS = AMR_BODY + "/chassis_link"
DRIVE_GRAPH = AMR_BODY + "/differential_drive"
DRIVE_MAX_M = 3.0            # per command
DRIVE_MAX_TURN_DEG = 180.0   # per command
DRIVE_V, DRIVE_V_MIN = 0.25, 0.05      # m/s
DRIVE_W, DRIVE_W_MIN = 0.6, 0.12       # rad/s
DRIVE_TOL_M, DRIVE_TOL_RAD = 0.01, math.radians(0.7)
DRIVE_DV = 0.02              # m/s per control tick (2 physics steps): speed-up ramp
DRIVE_MARGIN_CM = 2.0
# robot outline in the chassis frame (cm), measured with PhysX overlap queries at arm HOME:
# (min xyz, max xyz) of the body with the KLT box, and of the arm reaching over the front
DRIVE_BOXES = (((-27, -22, 3), (27, 31, 46)), ((26, 7, 43), (44, 18, 55)))


# The asset puts velocity drives (target 0) with this much damping on the unpowered
# casters: 1e6 on the rolling joints, 1e5 on the swivels. That works as a brake: the
# casters skid, and a turn in place barely moves. While driving, use light damping.
CASTER_DAMPING = {"wheel": 10.0, "bracket": 100.0}
# They also have friction 1.0 against the floor. A turn in place drags them sideways: in 2 s
# at 0.6 rad/s the AMR turned 29 deg, against 53 deg with this friction (n = 1 each).
CASTER_FRICTION = 0.05
CASTER_MATERIAL = "/World/MMRCasterMaterial"
DRIVE_WHEEL_DAMPING = 1.0e4      # authored 1e3: the wheels lagged far behind the command


def _amr_drive_mode(driving):
    """Set the drive-mode joint damping and caster friction (session layer), or go back to
    the asset's values."""
    st = stage()
    with Usd.EditContext(st, st.GetSessionLayer()):
        vals = {f"joint_{c}_{k}": v for c in ("fl", "fr", "bl", "br") for k, v in CASTER_DAMPING.items()}
        vals.update(joint_L=DRIVE_WHEEL_DAMPING, joint_R=DRIVE_WHEEL_DAMPING)
        for jn, v in vals.items():
            a = UsdPhysics.DriveAPI.Get(st.GetPrimAtPath(f"{AMR_BODY}/{jn}"), "angular").GetDampingAttr()
            if driving:
                a.Set(v)
            else:
                a.Clear()
        if driving:
            mat = UsdShade.Material.Define(st, CASTER_MATERIAL)
            pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
            pm.CreateStaticFrictionAttr(CASTER_FRICTION)
            pm.CreateDynamicFrictionAttr(CASTER_FRICTION)
            PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim()).CreateFrictionCombineModeAttr("min")
        for c in ("FL", "FR", "BL", "BR"):
            col = st.GetPrimAtPath(f"{AMR_BODY}/{c}_Wheel_Link/Cylinder")
            if driving:
                UsdShade.MaterialBindingAPI.Apply(col).Bind(mat, UsdShade.Tokens.strongerThanDescendants, "physics")
            else:
                sp = st.GetSessionLayer().GetPrimAtPath(col.GetPath())
                if sp and "material:binding:physics" in sp.relationships:
                    col.RemoveProperty("material:binding:physics")


def release_amr():
    """Undo the pick's world anchors: free the AMR and put the arm base back on it."""
    st = stage()
    with Usd.EditContext(st, st.GetSessionLayer()):
        # couple the arm to the chassis before the world joints go away
        cj = st.GetPrimAtPath(ARM_AMR_JOINT)
        if cj.IsValid() and not cj.IsActive():
            cj.SetActive(True)
        for p in (ARM_WORLD_JOINT, ANCHOR_JOINT):
            if st.GetPrimAtPath(p).IsValid():
                st.RemovePrim(p)
    _amr_drive_mode(True)


def _amr_pose():
    """Chassis position (cm), yaw (rad) and quaternion wxyz, from PhysX."""
    t = get_physx_interface().get_rigidbody_transformation(AMR_CHASSIS)
    if not t["ret_val"]:
        return None
    x, y, z, w = t["rotation"]
    return np.array(t["position"], float), math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)), (w, x, y, z)


def _amr_start():
    """Authored chassis pose (cm, yaw), read from the file so that motion never changes it."""
    sid = omni.usd.get_context().get_stage_id()
    c = getattr(builtins, "_MMR_AMR_START", None)
    if c is None or c[0] != sid:
        st = Usd.Stage.Open(stage().GetRootLayer().realPath)
        m = UsdGeom.Xformable(st.GetPrimAtPath(AMR_CHASSIS)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        d = m.TransformDir(Gf.Vec3d(1, 0, 0))
        c = (sid, np.array(m.ExtractTranslation(), float), math.atan2(d[1], d[0]))
        builtins._MMR_AMR_START = c
    return c[1], c[2]


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _scene_xy(p, yaw):
    return {"x_m": round(float(p[0]) / 100.0, 2), "y_m": round(float(p[1]) / 100.0, 2),
            "heading_deg": round(math.degrees(_wrap(yaw)), 1)}


def amr_offset():
    """AMR displacement from its start pose, in the start frame, and its scene coordinates."""
    p0, y0 = _amr_start()
    cur = None if omni.timeline.get_timeline_interface().is_stopped() else _amr_pose()
    if cur is None:
        return {"forward_m": 0.0, "left_m": 0.0, "turn_deg": 0.0, "at_start": True, **_scene_xy(p0, y0)}
    d, c, sn = (cur[0] - p0) / 100.0, math.cos(y0), math.sin(y0)
    f, l, a = d[0] * c + d[1] * sn, -d[0] * sn + d[1] * c, math.degrees(_wrap(cur[1] - y0))
    return {"forward_m": round(float(f), 3), "left_m": round(float(l), 3), "turn_deg": round(a, 1),
            "at_start": bool(math.hypot(f, l) < 0.02 and abs(a) < 2.0), **_scene_xy(cur[0], cur[1])}


def _drive_hits(pos, yaw, top=None):
    """Obstacles touching the robot's outline if the chassis were at pos (cm), yaw (rad).
    `top` (cm) raises the outline to that height, to count table tops as well."""
    import carb
    q = get_physx_scene_query_interface()
    found = set()

    def cb(h):
        b = h.rigid_body
        if b.startswith((AMR_BODY, ROBOT, SMALL_KLT)):
            return True
        if b.startswith(YOGURT):
            yp = get_physx_interface().get_rigidbody_transformation(YOGURT)["position"]
            now = np.array(yp, float)
            if now[2] > 3.0 and _yogurt_in_box(now):
                return True          # riding in the KLT box
        found.add(b)
        return True
    c, s = math.cos(yaw), math.sin(yaw)
    for lo, hi in DRIVE_BOXES:
        hi = hi if top is None else (hi[0], hi[1], top)
        m = [(a + b) / 2 for a, b in zip(lo, hi)]
        e = [(b - a) / 2 + (DRIVE_MARGIN_CM if i < 2 else 0.0) for i, (a, b) in enumerate(zip(lo, hi))]
        q.overlap_box(carb.Float3(*e), carb.Float3(float(pos[0] + c * m[0] - s * m[1]),
                                                   float(pos[1] + s * m[0] + c * m[1]), float(pos[2] + m[2])),
                      carb.Float4(0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)), cb, False)
    return sorted(found)


def _yogurt_in_box(yp):
    """Is the point (cm) inside the KLT box's side of the outline, in the chassis frame?"""
    p, yaw, _ = _amr_pose()
    d = yp - p
    x, y = d[0] * math.cos(yaw) + d[1] * math.sin(yaw), -d[0] * math.sin(yaw) + d[1] * math.cos(yaw)
    lo, hi = DRIVE_BOXES[0]
    return lo[0] - 3 < x < hi[0] and 15 < y < hi[1] + 5


def _path_blocked(pos, yaw, turn, dist, top=None):
    """Walk the planned path (turn, then straight). None if free, else where it is blocked."""
    n = int(abs(turn) / math.radians(5)) + 1
    for i in range(1, n + 1):
        h = _drive_hits(pos, yaw + turn * i / n, top)
        if h:
            return {"blocked_by": h, "clear_turn_deg": round(math.degrees(turn * (i - 1) / n), 1), "clear_forward_m": 0.0}
    yaw += turn
    n = int(abs(dist) / 0.03) + 1
    for i in range(1, n + 1):
        d = dist * i / n
        h = _drive_hits(pos + 100 * d * np.array([math.cos(yaw), math.sin(yaw), 0.0]), yaw, top)
        if h:
            return {"blocked_by": h, "clear_turn_deg": round(math.degrees(turn), 1),
                    "clear_forward_m": round(dist * (i - 1) / n, 2)}
    return None


def _drive_cmd(v, w):
    """Write a body velocity (m/s, rad/s) into the AMR's DifferentialController node."""
    import omni.graph.core as og
    dc = DRIVE_GRAPH + "/differential_controller.inputs:"
    og.Controller.set(og.Controller.attribute(dc + "linearVelocity"), float(v))
    og.Controller.set(og.Controller.attribute(dc + "angularVelocity"), float(w))
    # a parked AMR falls asleep in PhysX and a new wheel target alone does not wake it
    sid = UsdUtils.StageCache.Get().GetId(stage()).ToLongInt()
    get_physx_simulation_interface().wake_up(sid, PhysicsSchemaTools.sdfPathToInt(AMR_CHASSIS))


def _setup_drive_graph():
    """Take the two velocity inputs over from the ROS 2 twist subscriber, and point the
    ArticulationController at the articulation root (the asset names chassis_link, one level
    below it, which Isaac Sim 6.2 rejects: no wheel would ever get a command)."""
    import omni.graph.core as og
    st = stage()
    c = og.Controller
    with Usd.EditContext(st, st.GetSessionLayer()):
        for k in ("linearVelocity", "angularVelocity"):
            a = c.attribute(f"{DRIVE_GRAPH}/differential_controller.inputs:{k}")
            for src in a.get_upstream_connections():
                c.disconnect(src, a)
        c.set(c.attribute(DRIVE_GRAPH + "/articulation_controller.inputs:robotPath"), AMR_BODY)


async def _drive_prepare():
    """Make the AMR free to drive and the simulation run."""
    tl = omni.timeline.get_timeline_interface()
    yg = None
    if tl.is_stopped() or not getattr(builtins, "_MMR_DRIVE_READY", False):
        # After a pick the AMR is anchored to the world, and removing that joint while playing
        # does not free it (PhysX keeps the fixed base). Restart the simulation: the AMR and
        # the arm are at their start poses then anyway; only the yogurt has to be put back.
        if not tl.is_stopped():
            yg = get_physx_interface().get_rigidbody_transformation(YOGURT)
            tl.stop()
            await frames(3)
        builtins._MMR_BACK = None
        apply_preplay_overrides(anchor=False)
        _setup_drive_graph()
        builtins._MMR_DRIVE_READY = True
    _drive_cmd(0, 0)
    if not tl.is_playing():
        tl.play()
        await frames(2)
    if yg is not None and yg["ret_val"]:
        x, y, z, w = yg["rotation"]
        rp = RigidPrim(prim_paths_expr=YOGURT, name="mmr_drive_yogurt")
        rp.initialize()
        rp.set_world_poses(np.array([list(yg["position"])], np.float32), np.array([[w, x, y, z]], np.float32))
        rp.set_velocities(np.zeros((1, 6), np.float32))
    await step(90)


def _arm_gap():
    base = np.array(get_physx_interface().get_rigidbody_transformation(BASE)["position"], float)
    return float(np.linalg.norm(base - _amr_pose()[0]))


async def _drive_move(turn, dist, out, gap0, vmax=DRIVE_V):
    """Turn in place by `turn` (rad), then go straight `dist` (m). Closed loop on the
    simulator's chassis pose (stands in for odometry). True, or False with out["reason"]."""
    p0, y0, _ = _amr_pose()
    goal_yaw, turned, last_yaw = y0 + turn, 0.0, y0
    u = np.array([math.cos(goal_yaw), math.sin(goal_yaw)])
    for kind, target in (("turn", turn), ("straight", dist)):
        if target == 0:
            continue
        s0, best, t_best, sgn = _amr_pose()[0], None, time.perf_counter(), math.copysign(1, target)
        v = 0.0
        while True:
            pos, yaw, _ = _amr_pose()
            turned += _wrap(yaw - last_yaw)
            last_yaw = yaw
            yerr = turn - turned
            if abs(_arm_gap() - gap0) > 1.0:
                out["reason"] = "ARM_DETACHED"
                return False
            if kind == "turn":
                rem, tol = yerr, DRIVE_TOL_RAD
                w = math.copysign(min(DRIVE_W, max(DRIVE_W_MIN, 1.5 * abs(rem))), rem)
                ahead = _drive_hits(pos, yaw + sgn * math.radians(4)) if abs(rem) > math.radians(4) else []
            else:
                d = (pos - s0)[:2] / 100.0
                rem, tol = target - float(d @ u), DRIVE_TOL_M
                want = math.copysign(min(vmax, max(DRIVE_V_MIN, 1.2 * abs(rem))), rem)
                v = min(want, v + DRIVE_DV) if want > 0 else max(want, v - DRIVE_DV)
                # steer back onto the line: cross-track error (m, + = left of it)
                cross = float(-d[0] * u[1] + d[1] * u[0])
                fix = -math.copysign(min(0.15, 1.0 * abs(cross)), cross) * sgn if abs(rem) > 0.15 else 0.0
                w = min(max(2.0 * (yerr + fix), -0.4), 0.4)
                look = 6.0 + 100.0 * max(0.0, abs(v) - DRIVE_V)
                ahead = (_drive_hits(pos + sgn * look * np.array([*u, 0.0]), yaw)
                         if abs(rem) > look / 100.0 else [])
            if abs(rem) <= tol:
                break
            if ahead:
                out.update(reason="BLOCKED", moved=True, blocked_by=ahead)
                return False
            if best is None or abs(rem) < best - tol / 2:
                best, t_best = abs(rem), time.perf_counter()
            elif time.perf_counter() - t_best > 6.0:
                out["reason"] = "STALLED"
                return False
            _drive_cmd(v, w)
            await step(2)
        _drive_cmd(0, 0)
        await step(30)
    return True


def _arc_pose(c, r, d, a, z):
    """Chassis position (cm) and heading at angle `a` of a circle driven in direction d (+1 = left)."""
    return np.array([c[0] + r * math.cos(a), c[1] + r * math.sin(a), z]), a + d * math.pi / 2


def _arc_hits(c, r, d, a0, sweep, z, step_rad):
    """First obstacles on the arc, as (swept angle that is still free, obstacles), or None."""
    n = max(1, math.ceil(sweep / step_rad))
    for i in range(n + 1):
        h = _drive_hits(*_arc_pose(c, r, d, a0 + d * sweep * i / n, z), GRID_Z[1])
        if h:
            return sweep * max(0, i - 1) / n, h
    return None


async def _drive_arc(c, r, d, sweep, out, gap0, vmax):
    """Drive `sweep` (rad) along the circle of centre c and radius r (cm), forward, turning left
    (d = 1) or right (d = -1). The robot must already stand on it, heading along it. Closed loop
    like _drive_move."""
    c, R = np.array(c[:2], float), r / 100.0
    rel = _amr_pose()[0][:2] - c
    last, done, v, worst = math.atan2(rel[1], rel[0]), 0.0, 0.0, 0.0
    best, t_best = None, time.perf_counter()
    try:
        while True:
            pos, yaw, _ = _amr_pose()
            rel = pos[:2] - c
            a = math.atan2(rel[1], rel[0])
            done += d * _wrap(a - last)
            last = a
            rem = (sweep - done) * R                                  # m left to drive
            off = float(np.linalg.norm(rel)) / 100.0 - R              # m, + = outside the circle
            worst = max(worst, abs(off))
            if abs(_arm_gap() - gap0) > 1.0:
                out["reason"] = "ARM_DETACHED"
                return False
            if rem <= DRIVE_TOL_M:
                break
            look = 6.0 + 100.0 * max(0.0, v - DRIVE_V)
            if rem > look / 100.0:
                p2, y2 = _arc_pose(c, 100.0 * (R + off), d, a + d * look / r, pos[2])
                ahead = _drive_hits(p2, y2)
                if ahead:
                    out.update(reason="BLOCKED", moved=True, blocked_by=ahead)
                    return False
            if best is None or rem < best - DRIVE_TOL_M / 2:
                best, t_best = rem, time.perf_counter()
            elif time.perf_counter() - t_best > 6.0:
                out["reason"] = "STALLED"
                return False
            v = min(vmax, max(DRIVE_V_MIN, 1.2 * rem), v + DRIVE_DV)
            head = a + d * (math.pi / 2 + min(max(1.5 * off, -0.25), 0.25))       # lean back onto the circle
            w = d * v / R + min(max(2.0 * _wrap(head - yaw), -0.4), 0.4)
            _drive_cmd(v, w)
            await step(2)
    finally:
        out["swept_deg"] = round(math.degrees(done), 1)
        out["off_path_cm"] = round(100 * worst, 1)                    # largest distance from the circle
    _drive_cmd(0, 0)
    await step(30)
    return True


async def _drive_run(job, out):
    """Common frame of every AMR motion: prepare, run `job(out, gap0)`, always stop the wheels."""
    t0 = time.perf_counter()

    def count(_dt):
        _PHYS["n"] += 1
    psub = get_physx_interface().subscribe_physics_step_events(count)     # step() needs it
    try:
        await _drive_prepare()
        ok = await job(out, _arm_gap())
        if ok:
            out["reason"] = "OK"
        return ok
    except asyncio.CancelledError:
        out["reason"] = "CANCELLED"
        return False
    except Abort as e:
        out.update(reason="ABORT", error=str(e))
        return False
    except Exception as e:
        out.update(reason="ERROR", error=f"{type(e).__name__}: {e}")
        return False
    finally:
        try:
            _drive_cmd(0, 0)
            if out.get("reason") not in ("CANCELLED", "ABORT", "ERROR"):
                await step(30)
        except Exception as e:
            out.setdefault("error", f"stopping: {e}")
        psub = None
        cur = _amr_pose()
        if cur is not None:
            out["amr_quat_wxyz"] = [round(float(v), 5) for v in cur[2]]
        out["amr"] = amr_offset()
        out["duration_s"] = round(time.perf_counter() - t0, 1)


async def _move_job(forward_m, turn_deg, out, gap0):
    """Turn in place, then go straight."""
    p0, y0, _ = _amr_pose()
    b = _path_blocked(p0, y0, math.radians(turn_deg), forward_m)
    if b:
        out.update(reason="BLOCKED", moved=False, **b)
        return False
    return await _drive_move(math.radians(turn_deg), forward_m, out, gap0)


async def _arc_job(radius_m, angle_deg, out, gap0):
    """Drive a curve forward: angle_deg along a circle of radius_m, + = to the left."""
    p, yaw, _ = _amr_pose()
    d, r, sweep = (1 if angle_deg > 0 else -1), 100.0 * radius_m, math.radians(abs(angle_deg))
    c = p[:2] + r * d * np.array([-math.sin(yaw), math.cos(yaw)])
    b = _arc_hits(c, r, d, yaw - d * math.pi / 2, sweep, p[2], 0.05 / radius_m)
    if b:
        out.update(reason="BLOCKED", moved=False, blocked_by=b[1], clear_angle_deg=round(math.degrees(d * b[0]), 1))
        return False
    return await _drive_arc(c, r, d, sweep, out, gap0, min(ARC_V, 0.6 * radius_m))


# ------------------------------------------------------------- named places --
# "go to the nearest table": the target is a piece of furniture. An occupancy grid is built
# from PhysX overlap queries, the path is planned on it for a disc that holds the robot in
# every heading, and the robot ends facing the target.
GRID_CM = 5.0
GRID_X, GRID_Y = (-400.0, 2800.0), (-1040.0, 880.0)      # the room, in blocks of 64 cells
GRID_Z = (4.0, 100.0)            # table tops count: the robot never drives under a table
NAV_CLEAR_CM = 54.0              # outline radius 50.2 (with DRIVE_MARGIN_CM) + 3.5 grid error
NAV_V = 0.5                      # m/s
NAV_MAX_GAP_CM = 150.0           # a goal farther than this from the target is no arrival
ARC_V, ARC_V_TIGHT = 0.4, 0.25   # m/s along a curve; the second one where there is little room
LAP_R_MAX_CM = 260.0             # widest lap around a place
LAP_MARGIN_CM = (4.0, 12.0)      # room to keep on both sides of a lap: at least, at most
LAPS_MAX = 5
PLACE_KINDS = (("table", r"^(mid_table|corner_table)"), ("chair", r"^Chair_"), ("bar", r"^bar_asm$"),
               ("door", r"^bar_door_asm$"), ("window", r"^Window_Group"))


def places():
    """{id: {kind, prims, rect}} of the furniture, numbered by distance from the start pose, so
    the ids do not change when the robot moves. The rects are read again on every call: furniture
    can be moved in the GUI."""
    st, sid = stage(), omni.usd.get_context().get_stage_id()
    c = getattr(builtins, "_MMR_PLACES", None)
    bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    if c is not None and c[0] == sid:
        for f in c[1].values():
            r = bb.ComputeWorldBound(st.GetPrimAtPath(f["prims"][0])).ComputeAlignedRange()
            if not r.IsEmpty():
                f["rect"] = [r.GetMin()[0], r.GetMin()[1], r.GetMax()[0], r.GetMax()[1]]
        return c[1]
    p0, found = _amr_start()[0], []
    for prim in st.GetPrimAtPath("/root/RoomScene").GetChildren():
        kind = next((k for k, rx in PLACE_KINDS if _re.search(rx, prim.GetName())), None)
        if kind is None or not prim.IsActive():
            continue
        for q in (prim.GetChildren() if kind == "chair" else [prim]):
            r = bb.ComputeWorldBound(q).ComputeAlignedRange()
            if r.IsEmpty():
                continue
            rect = [r.GetMin()[0], r.GetMin()[1], r.GetMax()[0], r.GetMax()[1]]
            twin = next((f for f in found if f["kind"] == kind and np.allclose(f["rect"], rect, atol=5.0)), None)
            if twin:                       # the scene holds one table twice at the same spot
                twin["prims"].append(str(q.GetPath()))
            else:
                found.append({"kind": kind, "prims": [str(q.GetPath())], "rect": rect})
    found.sort(key=lambda f: _rect_gap(f["rect"], p0))
    out, n = {}, {}
    for f in found:
        n[f["kind"]] = n.get(f["kind"], 0) + 1
        out[f"{f['kind']}_{n[f['kind']]}"] = f
    builtins._MMR_PLACES = (sid, out)
    return out


def _rect_gap(r, p):
    return math.hypot(max(r[0] - p[0], 0.0, p[0] - r[2]), max(r[1] - p[1], 0.0, p[1] - r[3]))


def _match_place(target):
    """'table' / 'nearest table' -> all tables; 'table_3' -> that one; 'start' -> 'start'."""
    t = _re.sub(r"[\s\-]+", "_", str(target).strip().lower())
    t = _re.sub(r"^(go_)?(to_)?(the_)?(nearest_|closest_)?", "", t)
    if t in ("start", "home", "start_pose"):
        return "start"
    if t in ("back", "previous", "where_you_were"):
        return "back"
    pl = places()
    if t in pl:
        return [t]
    t = _re.sub(r"s$", "", t)
    return [k for k, f in pl.items() if f["kind"] == t]


async def _nav_grid():
    """Occupied cells {(i, j): colliders} by recursive box queries (0.7 s for the whole room)."""
    import carb
    q = get_physx_scene_query_interface()
    occ, (z0, z1) = {}, GRID_Z
    yp = np.array(get_physx_interface().get_rigidbody_transformation(YOGURT)["position"], float)
    riding = yp[2] > 3.0 and _yogurt_in_box(yp)
    skip = (AMR_BODY, ROBOT, SMALL_KLT) + ((YOGURT,) if riding else ())

    def rec(i, j, n):
        hits, h2 = set(), n * GRID_CM / 2

        def cb(h):
            if not (h.rigid_body or h.collision).startswith(skip):
                hits.add(h.collision)
            return n == 1 or not hits
        q.overlap_box(carb.Float3(h2, h2, (z1 - z0) / 2),
                      carb.Float3(GRID_X[0] + i * GRID_CM + h2, GRID_Y[0] + j * GRID_CM + h2, (z0 + z1) / 2),
                      carb.Float4(0, 0, 0, 1), cb, False)
        if not hits:
            return
        if n == 1:
            occ[i, j] = hits
            return
        m = n // 2
        for a in (0, m):
            for b in (0, m):
                rec(i + a, j + b, m)
    nx, ny = (int((r[1] - r[0]) / GRID_CM) for r in (GRID_X, GRID_Y))
    for i in range(0, nx, 64):
        for j in range(0, ny, 64):
            rec(i, j, 64)
        await frames(1)
    return occ, (nx, ny)


def _cell(p):
    return int((p[0] - GRID_X[0]) // GRID_CM), int((p[1] - GRID_Y[0]) // GRID_CM)


def _center(c):
    return np.array([GRID_X[0] + (c[0] + 0.5) * GRID_CM, GRID_Y[0] + (c[1] + 0.5) * GRID_CM])


def _line_free(clear, a, b, need):
    n = int(np.linalg.norm(b - a) / (GRID_CM / 2)) + 1
    return all(clear[_cell(a + (b - a) * k / n)] >= need for k in range(n + 1))


def _route(clear, start):
    """Dijkstra from `start` (cm) over the cells with room for the robot, preferring some
    distance to obstacles. Returns (cost array, function goal cell -> waypoints in cm)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    ok = clear >= NAV_CLEAR_CM
    idx = np.arange(ok.size).reshape(ok.shape)
    w = 1.0 + np.clip((NAV_CLEAR_CM + 25.0 - clear) / 25.0, 0, 1)
    I, J, W = [], [], []
    nx, ny = ok.shape
    for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
        A = (slice(0, nx - di), slice(max(0, -dj), ny - max(0, dj)))
        B = (slice(di, nx), slice(max(0, dj), ny - max(0, -dj)))
        m = ok[A] & ok[B]
        I.append(idx[A][m]); J.append(idx[B][m]); W.append(math.hypot(di, dj) * GRID_CM * (w[A][m] + w[B][m]) / 2)
    g = coo_matrix((np.concatenate(W), (np.concatenate(I), np.concatenate(J))), shape=(ok.size,) * 2).tocsr()
    cost, pred = dijkstra(g, directed=False, indices=int(idx[_cell(start)]), return_predecessors=True)

    def path(goal):
        k, pts = int(idx[goal]), []
        while k >= 0:
            pts.append(_center(divmod(k, ny)))
            k = int(pred[k])
        pts = pts[::-1]
        pts[0] = np.array(start[:2], float)
        way, i = [], 0
        while i < len(pts) - 1:                       # keep only the corners
            j = len(pts) - 1
            while j > i + 1 and not _line_free(clear, pts[i], pts[j], NAV_CLEAR_CM):
                j -= 1
            way.append(pts[j])
            i = j
        return way
    return cost.reshape(ok.shape), path


async def _nav_map():
    """(occupied cells, clearance in cm of every cell)."""
    from scipy.ndimage import distance_transform_edt as edt
    occ, shape = await _nav_grid()
    blocked = np.zeros(shape, bool)
    for c in occ:
        blocked[c] = True
    blocked[0, :] = blocked[-1, :] = blocked[:, 0] = blocked[:, -1] = True
    return occ, edt(~blocked) * GRID_CM


async def _leave(clear, out, gap0):
    """Back (or go) straight out of a spot that is too tight to turn in."""
    p, yaw, _ = _amr_pose()
    if clear[_cell(p)] >= NAV_CLEAR_CM:
        return True
    u = np.array([math.cos(yaw), math.sin(yaw)])
    for k in range(1, 31):
        for d in (-0.05 * k, 0.05 * k):
            if (clear[_cell(p[:2] + 100 * d * u)] >= NAV_CLEAR_CM + 2 and _path_blocked(p, yaw, 0.0, d) is None):
                return await _drive_move(0.0, d, out, gap0)
    out.update(reason="BLOCKED", moved=False, blocked_by=_drive_hits(p, yaw) or ["no room to turn"])
    return False


async def _follow(way, out, gap0):
    """Drive the waypoints (cm), turning in place at each."""
    pts = [_amr_pose()[0][:2]] + way
    out["path_m"] = round(sum(float(np.linalg.norm(b - a)) for a, b in zip(pts, way)) / 100.0, 2)
    out["waypoints"] = len(way)
    for wp in way:
        p, yaw, _ = _amr_pose()
        d = wp - p[:2]
        dist = float(np.linalg.norm(d)) / 100.0
        if dist < 0.03:
            continue
        if not await _drive_move(_wrap(math.atan2(d[1], d[0]) - yaw), dist, out, gap0, NAV_V):
            return False
    return True


def _cells_of(occ, pid):
    """Occupied cells of a place."""
    pre = tuple(x + "/" for x in places()[pid]["prims"])
    return [c for c, hits in occ.items() if any((h + "/").startswith(pre) for h in hits)]


async def _pose_job(p1, y1, out, gap0):
    """Drive to a chassis pose (cm, yaw); the last part goes straight in."""
    _, clear = await _nav_map()
    if not await _leave(clear, out, gap0):
        return False
    cost, path = _route(clear, _amr_pose()[0])
    await frames(1)
    u = np.array([math.cos(y1), math.sin(y1)])
    # from behind the pose; from in front of it only where that is the way out
    for k in sorted(range(-30, 31), key=lambda k: (k < 0, abs(k))):
        q = p1[:2] - 5.0 * k * u
        if np.isfinite(cost[_cell(q)]) and _path_blocked(np.array([*q, p1[2]]), y1, 0.0, 0.05 * k) is None:
            break
    else:
        out.update(reason="UNREACHABLE", moved=False)
        return False
    if not await _follow(path(_cell(q))[:-1] + [q], out, gap0):
        return False
    if not await _drive_move(_wrap(y1 - _amr_pose()[1]), 0.0, out, gap0):
        return False
    p, yaw, _ = _amr_pose()
    d = float((p1[:2] - p[:2]) @ u) / 100.0
    return abs(d) < DRIVE_TOL_M or await _drive_move(_wrap(y1 - yaw), d, out, gap0)


async def _point_job(x, y, heading, out, gap0):
    """Drive to a point of the scene (cm), and turn to `heading` (rad) if one is given."""
    q = np.array([x, y])
    if not (GRID_X[0] < x < GRID_X[1] and GRID_Y[0] < y < GRID_Y[1]):
        out.update(reason="UNREACHABLE", moved=False, error="outside the room", room_m={
            "x": [v / 100.0 for v in GRID_X], "y": [v / 100.0 for v in GRID_Y]})
        return False
    occ, clear = await _nav_map()
    p, yaw, _ = _amr_pose()
    # look at the target first: nothing moves if it is no place to stand
    ok = clear >= NAV_CLEAR_CM
    start = _cell(p)
    if not ok[start]:                              # tight spot: plan from the nearest open cell
        I = np.argwhere(ok)
        start = tuple(int(v) for v in I[np.argmin(((I - np.array(start)) ** 2).sum(1))])
    cost, _ = _route(clear, _center(start))
    await frames(1)
    reach = np.isfinite(cost)
    if not reach[_cell(q)]:
        I = np.argwhere(reach)
        n = _center(tuple(I[np.argmin(((I - np.array(_cell(q))) ** 2).sum(1))]))
        near = min(occ, key=lambda c: float(np.linalg.norm(_center(c) - q)))
        out.update(reason="UNREACHABLE", moved=False, nearest_free={"x_m": round(float(n[0]) / 100.0, 2),
                                                                    "y_m": round(float(n[1]) / 100.0, 2)},
                   distance_to_it_m=round(float(np.linalg.norm(n - q)) / 100.0, 2), obstacle=sorted(occ[near])[0],
                   obstacle_distance_m=round(float(np.linalg.norm(_center(near) - q)) / 100.0, 2))
        return False
    if not await _leave(clear, out, gap0):
        return False
    _, path = _route(clear, _amr_pose()[0])
    if not await _follow(path(_cell(q))[:-1] + [q], out, gap0):
        return False
    return heading is None or await _drive_move(_wrap(heading - _amr_pose()[1]), 0.0, out, gap0)


async def _goto_job(ids, out, gap0):
    """Drive to the nearest reachable place of `ids` and face it."""
    from scipy.ndimage import distance_transform_edt as edt
    occ, clear = await _nav_map()
    if not await _leave(clear, out, gap0):
        return False
    pos = _amr_pose()[0]
    cost, path = _route(clear, pos)
    await frames(1)
    reach, best = np.isfinite(cost), None
    for pid in ids:
        mine = np.zeros(clear.shape, bool)
        for c in _cells_of(occ, pid):
            mine[c] = True
        if not mine.any():
            continue
        gap, near = edt(~mine, return_indices=True)
        gap = gap * GRID_CM
        g0 = float(gap[_cell(pos)])
        gmin = float(gap[reach].min())
        if gmin > NAV_MAX_GAP_CM or (best and g0 >= best[0]):
            continue
        cand = np.where(reach & (gap <= gmin + 5.0), cost, np.inf)
        goal = np.unravel_index(int(np.argmin(cand)), clear.shape)
        best = (g0, pid, goal, _center((near[0][goal], near[1][goal])))
    if best is None:
        out.update(reason="UNREACHABLE", moved=False)
        return False
    _, pid, goal, face = best
    out["place"] = pid
    if not await _follow(path(goal), out, gap0):
        return False
    p, yaw, _ = _amr_pose()
    d = face - p[:2]
    if not await _drive_move(_wrap(math.atan2(d[1], d[0]) - yaw), 0.0, out, gap0):
        return False
    p = _amr_pose()[0][:2]
    out["gap_m"] = round(float(min(np.linalg.norm(_center(c) - p) for c in _cells_of(occ, pid))) / 100.0, 2)
    return True


def _lap_circles(rect, z, dirs):
    """Circles around a place that the robot can drive all the way, roomiest first:
    [(margin, centre, radius, direction)] in cm. The margin is free on both sides."""
    c = np.array([(rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2])
    r0, dr, found = max(rect[2] - rect[0], rect[3] - rect[1]) / 2 + 20.0, 4.0, []
    for d in dirs:
        run = []                                   # the innermost band of free radii
        for r in np.arange(r0, LAP_R_MAX_CM, dr):
            if _arc_hits(c, r, d, 0.0, 2 * math.pi, z, math.radians(5)) is None:
                run.append(float(r))
            elif len(run) > 1:
                break
            else:
                run = []
        m = min((run[-1] - run[0]) / 2, LAP_MARGIN_CM[1]) if run else 0.0
        r = run[0] + m if run else 0.0
        if m >= LAP_MARGIN_CM[0] and _arc_hits(c, r, d, 0.0, 2 * math.pi, z, math.radians(2)) is None:
            found.append((m, c, r, d))
    return sorted(found, key=lambda x: -x[0])


def _lap_entry(cost, c, r, d, z):
    """Cheapest way onto the circle: a point where the robot can turn, then straight along the
    tangent. (point, heading, straight cm), or None."""
    cand = []
    for deg in range(0, 360, 5):
        q, yaw = _arc_pose(c, r, d, math.radians(deg), z)
        u = np.array([math.cos(yaw), math.sin(yaw)])
        for back in range(0, 151, 10):
            p = q[:2] - back * u
            k = cost[_cell(p)]
            if np.isfinite(k):
                cand.append((float(k) + back, deg, back, p, yaw))
                break
    for _, _, back, p, yaw in sorted(cand, key=lambda x: x[:3]):
        if _path_blocked(np.array([*p, z]), yaw, 0.0, back / 100.0, GRID_Z[1]) is None:
            return p, yaw, back
    return None


async def _circle_job(ids, laps, dirs, out, gap0):
    """Drive `laps` laps around the nearest place of `ids` that has room all the way round."""
    pos = _amr_pose()[0]
    pl, skipped = places(), []
    for pid in sorted(ids, key=lambda k: _rect_gap(pl[k]["rect"], pos)):
        circles = _lap_circles(pl[pid]["rect"], pos[2], dirs)
        await frames(1)
        if circles:
            break
        skipped.append(pid)
    out["skipped_no_room"] = skipped              # nearer places that cannot be circled
    if len(skipped) == len(ids):
        ok = [k for k, f in pl.items() if f["kind"] == "table" and k not in ids and _lap_circles(f["rect"], pos[2], dirs)]
        out.update(reason="NO_ROOM", moved=False, can_circle=ok)
        return False
    _, clear = await _nav_map()
    if not await _leave(clear, out, gap0):
        return False
    cost, path = _route(clear, _amr_pose()[0])
    await frames(1)
    for m, c, r, d in circles:
        entry = _lap_entry(cost, c, r, d, pos[2])
        if entry:
            break
    else:
        out.update(reason="UNREACHABLE", moved=False)
        return False
    p, yaw, back = entry
    out.update(place=pid, laps=laps, direction="counterclockwise" if d > 0 else "clockwise",
               radius_m=round(float(r) / 100.0, 2))
    if not await _follow(path(_cell(p))[:-1] + [p], out, gap0):
        return False
    if not await _drive_move(_wrap(yaw - _amr_pose()[1]), back / 100.0, out, gap0):
        return False
    return await _drive_arc(c, r, d, 2 * math.pi * laps, out, gap0, ARC_V if m >= 8.0 else ARC_V_TIGHT)


async def steps_main(steps, out):
    """Run the checked steps [(kind, args, requested)] in order; stop at the first that fails.
    One step reports straight into `out`, several into out["steps"]."""
    async def job(out, gap0):
        before = getattr(builtins, "_MMR_BACK", None)            # where the previous command began
        p, yaw, _ = _amr_pose()
        builtins._MMR_BACK = here = (p, yaw)
        many = len(steps) > 1
        if many:
            out["steps"] = []
        for i, (kind, args, req) in enumerate(steps):
            o = out
            if many:
                o = {"step": i + 1, "requested": req, "status": "running"}
                out["steps"].append(o)
            if kind == "move":
                ok = await _move_job(*args, o, gap0)
            elif kind == "arc":
                ok = await _arc_job(*args, o, gap0)
            elif kind == "circle":
                ok = await _circle_job(*args, o, gap0)
            elif kind == "point":
                ok = await _point_job(*args, o, gap0)
            elif args[0] == "start":
                ok = await _pose_job(*_amr_start(), o, gap0)
            elif args[0] == "back":
                to = here if i else before
                if to is None:
                    o.update(reason="UNREACHABLE", moved=False, error="no earlier position to go back to")
                    ok = False
                else:
                    ok = await _pose_job(*to, o, gap0)
            else:
                ok = await _goto_job(*args, o, gap0)
            if many:
                o.update(status="done", success=ok, amr=amr_offset())
                if ok:
                    o["reason"] = "OK"
                else:
                    out.update(reason=o.get("reason", "FAILED"), failed_step=i + 1)
            if not ok:
                return False
        return True
    return await _drive_run(job, out)


# =============================================================== agent API ===
# A fixed, JSON-returning surface for an external agent. It is reached through
# Isaac Sim's code server (isaacsim.code_editor.python_server, localhost:8226)
# by the client skills/yogurt-pick/scripts/mmr.py, which only ever sends calls
# like `mmr_api.state()`. Every method returns a JSON-serialisable dict.
import json as _json
import re as _re


class MmrApi:
    VERSION = "0.4.0"

    def _err(self, msg, **kw):
        return {"ok": False, "error": msg, **kw}

    # ---------------------------------------------------------------- read --
    def state(self):
        st = stage()
        tl = omni.timeline.get_timeline_interface()
        out = {
            "ok": True,
            "api_version": self.VERSION,
            "stage_loaded": (st is not None and st.GetPrimAtPath(YOGURT).IsValid()
                             and os.path.normpath(st.GetRootLayer().realPath) == os.path.normpath(STAGE_PATH)),
            "stage_path": (st.GetRootLayer().realPath if st is not None else None),
            "timeline": "playing" if tl.is_playing() else ("stopped" if tl.is_stopped() else "paused"),
            "task_running": task_running(),
            "reset_pending": bool(getattr(builtins, "_MMR_RESET_BUSY", False)),
            "run_id": int(getattr(builtins, "_MMR_RUN_ID", 0)),
            "offset_range_cm": {"x": list(OFFSET_X_RANGE_CM), "y": list(OFFSET_Y_RANGE_CM)},
        }
        if out["stage_loaded"]:
            dx, dy = yogurt_offset_base_cm()
            _, _, yc = world_aabb(YOGURT)
            out["yogurt_offset_cm"] = [round(float(dx), 2), round(float(dy), 2)]
            out["yogurt_world"] = [round(float(v), 2) for v in yc]
            out["amr"] = amr_offset()
            out["drive_running"] = drive_running()
        return out

    # ---------------------------------------------------------------- view --
    def show_demo_camera(self):
        """Point the active viewport at DEMO_CAMERA (called by `mmr.py load`)."""
        st = stage()
        if st is None or not st.GetPrimAtPath(DEMO_CAMERA).IsValid():
            return self._err(f"camera {DEMO_CAMERA} not in the open stage")
        try:
            from omni.kit.viewport.utility import get_active_viewport
            vp = get_active_viewport()
        except ImportError:
            vp = None
        if vp is None:
            return self._err("no active viewport")
        vp.camera_path = DEMO_CAMERA
        return {"ok": True, "camera": str(vp.camera_path)}

    def result(self, tail=8):
        t = getattr(builtins, "_SO101_TASK", None)
        rid = int(getattr(builtins, "_MMR_RUN_ID", 0))
        if t is None:
            return {"ok": True, "run_id": rid, "status": "never_run"}
        msgs = list(_RUN_MSGS)
        out = {"ok": True, "run_id": rid, "messages_tail": msgs[-int(tail):]}
        if not t.done():
            out["status"] = "running"
            phases = [m for m in msgs if "phase " in m]
            out["phase"] = phases[-1].replace("[so101] ", "") if phases else "starting"
            return out
        if t.cancelled():
            out.update(status="done", success=False, reason="CANCELLED")
            return out
        success = bool(t.result())
        out.update(status="done", success=success, reason="OK" if success else self._reason(msgs))
        for m in msgs:
            if "bottle center world" in m:
                g = _re.search(r"world \[([^\]]+)\]", m)
                if g:
                    out["bottle_world"] = [float(v) for v in g.group(1).split(",")]
            if m.startswith("[so101] RESULT"):
                g = _re.search(r"\(([\d.]+) s wall\)", m)
                if g:
                    out["duration_s"] = float(g.group(1))
            if "END: SO-101 at HOME" in m:
                out["arm_home_at_end"] = True
        return out

    @staticmethod
    def _reason(msgs):
        txt = "\n".join(msgs)
        for key, code in (("GRASP_FAIL", "GRASP_FAIL"), ("plan FAILED", "PLAN_FAIL"), ("plan False", "PLAN_FAIL"),
                          ("turn guard:", "TURN_GUARD"), ("ABORT:", "ABORT"), ("ERROR", "ERROR"),
                          ("cancelled", "CANCELLED"), ("inside KLT XY", "NOT_IN_KLT")):
            if key in txt:
                return code
        return "FAILED"

    # --------------------------------------------------------------- write --
    def reset_yogurt(self, dx_cm=0.0, dy_cm=0.0):
        """Place the yogurt at (dx, dy) cm from its original pose (SO-101 base frame).
        Stops the timeline (scene reset), then writes the pose a few frames later."""
        if task_running():
            return self._err("task running")
        if getattr(builtins, "_MMR_RESET_BUSY", False):
            return self._err("reset already pending")
        cx, cy = _clamp_offset(float(dx_cm), float(dy_cm))
        builtins._MMR_RESET_BUSY, builtins._MMR_BACK = True, None

        async def _do():
            try:
                omni.timeline.get_timeline_interface().stop()
                await frames(3)
                set_yogurt_offset_base_cm(cx, cy)
                w = getattr(builtins, "_SO101_WIN", None)
                if w is not None:
                    w.on_read()
            finally:
                builtins._MMR_RESET_BUSY = False
        asyncio.ensure_future(_do())
        return {"ok": True, "pending": True, "requested_cm": [float(dx_cm), float(dy_cm)],
                "applied_cm": [cx, cy], "clamped": abs(cx - dx_cm) > 1e-6 or abs(cy - dy_cm) > 1e-6}

    def start_pick(self):
        """Start pick -> lift -> turn -> drop into the KLT -> HOME. Returns at once; poll result()."""
        if task_running():
            return self._err("task already running")
        if getattr(builtins, "_MMR_RESET_BUSY", False):
            return self._err("reset pending, retry in a moment")
        st = stage()
        if st is None or not st.GetPrimAtPath(YOGURT).IsValid():
            return self._err("stage not loaded")
        a = amr_offset()
        if not a["at_start"]:
            return self._err("the AMR is not at its start pose, where the pick works: call reset_yogurt "
                             "or reset_scene first (both put the AMR back)", amr=a)
        dx, dy = yogurt_offset_base_cm()
        cx, cy = _clamp_offset(dx, dy)
        if abs(cx - dx) > 0.05 or abs(cy - dy) > 0.05:
            return self._err("yogurt outside the allowed range: call reset_yogurt first",
                             yogurt_offset_cm=[dx, dy])
        start_task()
        w = getattr(builtins, "_SO101_WIN", None)
        if w is not None:
            w.status.text = f"running (agent run {builtins._MMR_RUN_ID})..."
            builtins._SO101_TASK.add_done_callback(w._done)
        return {"ok": True, "run_id": builtins._MMR_RUN_ID, "yogurt_offset_cm": [round(dx, 2), round(dy, 2)]}

    def _check_step(self, s):
        """One step dict -> (kind, args, requested), or an error dict. Nothing moves here."""
        do = s.get("do")
        if do == "drive":
            f, t = float(s.get("forward_m", 0.0)), float(s.get("turn_deg", 0.0))
            if not (math.isfinite(f) and math.isfinite(t)) or (f == 0 and t == 0):
                return self._err("give a forward distance (m) and/or a turn (deg)")
            if abs(f) > DRIVE_MAX_M or abs(t) > DRIVE_MAX_TURN_DEG:
                return self._err(f"limit per command: {DRIVE_MAX_M:g} m and {DRIVE_MAX_TURN_DEG:g} deg")
            return "move", (f, t), {"forward_m": f, "turn_deg": t}
        if do == "arc":
            r, a = float(s.get("radius_m", 1.0)), float(s.get("angle_deg", 0.0))
            if not (0.3 <= r <= 5.0 and 0 < abs(a) <= 360.0):
                return self._err("arc needs a radius of 0.3 to 5 m and an angle up to 360 deg (+ = left, - = right)")
            return "arc", (r, a), {"radius_m": r, "angle_deg": a}
        if do not in ("goto", "circle"):
            return self._err(f"unknown action {do!r}", actions=["goto", "circle", "drive", "arc"])
        if do == "goto" and s.get("place") is None:
            x, y, h = float(s["x_m"]), float(s["y_m"]), s.get("heading_deg")
            if not all(math.isfinite(v) for v in (x, y, float(h or 0.0))):
                return self._err("give x and y in m")
            return ("point", (100.0 * x, 100.0 * y, None if h is None else math.radians(float(h))),
                    {"x_m": x, "y_m": y, "heading_deg": h})
        target = str(s.get("place"))
        ids = _match_place(target)
        if not ids or (do == "circle" and isinstance(ids, str)):
            return self._err(f"unknown place {target!r}", kinds=[k for k, _ in PLACE_KINDS] + ["start", "back"],
                             ids=[k for k in places() if not k.startswith("chair")])
        if do == "goto":
            return "goto", (ids,), {"goto": target}
        n, way = int(s.get("laps", 1)), s.get("direction")
        dirs = {None: (1, -1), "counterclockwise": (1,), "clockwise": (-1,)}.get(way)
        if dirs is None or not 1 <= n <= LAPS_MAX:
            return self._err(f"circle takes 1 to {LAPS_MAX} laps, clockwise or counterclockwise")
        return "circle", (ids, n, dirs), {"circle": target, "laps": n, "direction": way}

    def start_steps(self, steps):
        """Run movement steps in order, e.g. [{"do": "circle", "place": "table"}, {"do": "goto",
        "place": "back"}]. All are checked first. Returns at once; poll drive_result()."""
        if task_running():
            return self._err("task already running")
        if getattr(builtins, "_MMR_RESET_BUSY", False):
            return self._err("reset pending, retry in a moment")
        st = stage()
        if st is None or not st.GetPrimAtPath(DRIVE_GRAPH).IsValid():
            return self._err("stage not loaded")
        if not 1 <= len(steps) <= 20:
            return self._err("give 1 to 20 steps")
        plan = []
        for i, s in enumerate(steps):
            try:
                c = self._check_step(s)
            except (KeyError, TypeError, ValueError) as e:
                c = self._err(f"bad value: {e}")
            if isinstance(c, dict):
                return {**c, "step": i + 1} if len(steps) > 1 else c
            plan.append(c)
        return self._launch(steps_main, (plan,), plan[0][2] if len(plan) == 1 else [c[2] for c in plan])

    def start_drive(self, forward_m=0.0, turn_deg=0.0):
        """Drive the AMR: turn in place (+ = left), then go straight (+ = forward).
        Returns at once; poll drive_result()."""
        return self.start_steps([{"do": "drive", "forward_m": forward_m, "turn_deg": turn_deg}])

    @staticmethod
    def _launch(fn, args, requested):
        did = int(getattr(builtins, "_MMR_DRIVE_ID", 0)) + 1
        out = {"drive_id": did, "requested": requested}
        builtins._MMR_DRIVE_ID, builtins._MMR_DRIVE_OUT = did, out
        builtins._MMR_DRIVE_TASK = asyncio.ensure_future(fn(*args, out))
        return {"ok": True, "drive_id": did}

    def places(self, kind=None):
        """Places start_goto() accepts, nearest first. distance_m is from the chassis centre to
        the edge of the place, bearing_deg is relative to the robot's heading (+ = left)."""
        st = stage()
        if st is None or not st.GetPrimAtPath(DRIVE_GRAPH).IsValid():
            return self._err("stage not loaded")
        p, yaw = _amr_start()
        if not omni.timeline.get_timeline_interface().is_stopped():
            p, yaw, _ = _amr_pose()
        rows = []
        for pid, f in places().items():
            r = f["rect"]
            d = np.array([(r[0] + r[2]) / 2, (r[1] + r[3]) / 2]) - p[:2]
            rows.append({"id": pid, "kind": f["kind"], "distance_m": round(_rect_gap(r, p) / 100.0, 2),
                         "bearing_deg": round(math.degrees(_wrap(math.atan2(d[1], d[0]) - yaw)))})
        rows.sort(key=lambda x: x["distance_m"])
        kinds = {k: sum(x["kind"] == k for x in rows) for k, _ in PLACE_KINDS}
        # the chairs are many: list them only when asked for
        rows = [x for x in rows if (x["kind"] == kind if kind else x["kind"] != "chair")]
        return {"ok": True, "kinds": {**kinds, "start": 1, "back": 1}, "places": rows, "amr": amr_offset()}

    def start_goto(self, target):
        """Drive to a place: an id from places(), a kind (= its nearest one), 'start', or 'back'
        (where the robot was before its last move). Returns at once; poll drive_result()."""
        return self.start_steps([{"do": "goto", "place": target}])

    def drive_result(self):
        t = getattr(builtins, "_MMR_DRIVE_TASK", None)
        if t is None:
            return {"ok": True, "status": "never_run"}
        out = {"ok": True, **builtins._MMR_DRIVE_OUT}
        if not t.done():
            return {**out, "status": "running", "amr": amr_offset()}
        ok = not t.cancelled() and bool(t.result())
        out.setdefault("reason", "CANCELLED")
        return {**out, "status": "done", "success": ok}

    def stop(self):
        """Cancel a running task and pause the simulation (arm stays where it is)."""
        was = task_running()
        stop_task()
        omni.timeline.get_timeline_interface().pause()
        return {"ok": True, "was_running": was}

    def reset_scene(self):
        """Stop the timeline: PhysX restores every body to its authored pose (arm at HOME)."""
        if task_running():
            return self._err("task running: call stop first")
        builtins._MMR_BACK = None
        omni.timeline.get_timeline_interface().stop()
        return {"ok": True}


builtins.mmr_api = MmrApi()


# ==================================================================== UI ====
class PickTaskWindow:
    def __init__(self):
        import omni.ui as ui
        self.ui = ui
        self.win = ui.Window("SO-101 Pick Task", width=380, height=300)
        self._busy_sync = False
        with self.win.frame:
            with ui.VStack(spacing=6, height=0):
                ui.Label("Yogurt offset from original pose (SO-101 base frame, cm)", height=20)
                with ui.HStack(height=24):
                    ui.Label("X", width=20)
                    self.fx = ui.FloatSlider(min=OFFSET_X_RANGE_CM[0], max=OFFSET_X_RANGE_CM[1], step=0.1)
                with ui.HStack(height=24):
                    ui.Label("Y", width=20)
                    self.fy = ui.FloatSlider(min=OFFSET_Y_RANGE_CM[0], max=OFFSET_Y_RANGE_CM[1], step=0.1)
                ui.Label(f"Allowed X {OFFSET_X_RANGE_CM[0]:+.0f}..{OFFSET_X_RANGE_CM[1]:+.0f}, Y {OFFSET_Y_RANGE_CM[0]:+.0f}..{OFFSET_Y_RANGE_CM[1]:+.0f} cm; Y+ = toward the AMR body.  Drag in the viewport also works (stopped timeline),"
                         " then press 'Read from viewport'.", word_wrap=True, height=34,
                         style={"color": 0xFF909090})
                self.pos = ui.Label("", height=20)
                with ui.HStack(height=28, spacing=4):
                    ui.Button("Read from viewport", clicked_fn=self.on_read)
                    ui.Button("Reset to original", clicked_fn=self.on_reset)
                with ui.HStack(height=36, spacing=4):
                    self.run_btn = ui.Button("Run pick task", clicked_fn=self.on_run,
                                             style={"background_color": 0xFF2E7D32})
                    ui.Button("Stop", clicked_fn=self.on_stop)
                self.status = ui.Label("idle", height=20, word_wrap=True)
        self.fx.model.add_value_changed_fn(lambda m: self.on_slider())
        self.fy.model.add_value_changed_fn(lambda m: self.on_slider())
        asyncio.ensure_future(self._init_async())

    async def _init_async(self):
        await ensure_stage()
        self.on_read()

    def _show(self, dx, dy):
        cx, cy = _clamp_offset(dx, dy)
        out = abs(cx - dx) > 0.05 or abs(cy - dy) > 0.05
        warn = "  OUT OF RANGE: Run will clamp it" if out else ""
        self.pos.text = f"offset X {dx:+.1f}  Y {dy:+.1f} cm{warn}"
        self.pos.style = {"color": 0xFF40C0FF if warn else 0xFFD0D0D0}

    def _can_edit(self):
        if task_running():
            self.status.text = "task running: position locked"
            return False
        return True

    def on_slider(self):
        if self._busy_sync or not self._can_edit():
            return
        dx, dy = self.fx.model.as_float, self.fy.model.as_float
        tl = omni.timeline.get_timeline_interface()
        if tl.is_stopped():
            set_yogurt_offset_base_cm(dx, dy)
            self.on_read()
        else:
            # stop() restores the pre-play transforms on the NEXT update, which
            # would overwrite a write made now: stop first, write afterwards.
            tl.stop()
            asyncio.ensure_future(self._apply_after_stop())

    async def _apply_after_stop(self):
        await frames(3)
        set_yogurt_offset_base_cm(self.fx.model.as_float, self.fy.model.as_float)
        self.on_read()

    def on_read(self):
        dx, dy = yogurt_offset_base_cm()
        self._busy_sync = True
        self.fx.model.set_value(dx)
        self.fy.model.set_value(dy)
        self._busy_sync = False
        self._show(dx, dy)

    def on_reset(self):
        if not self._can_edit():
            return
        self._busy_sync = True
        self.fx.model.set_value(0.0)
        self.fy.model.set_value(0.0)
        self._busy_sync = False
        self.on_slider()

    def on_run(self):
        if task_running():
            return
        asyncio.ensure_future(self._run_async())

    async def _run_async(self):
        dx, dy = yogurt_offset_base_cm()
        cx, cy = _clamp_offset(dx, dy)
        if abs(cx - dx) > 0.05 or abs(cy - dy) > 0.05:   # e.g. dragged out of range in the viewport
            omni.timeline.get_timeline_interface().stop()
            await frames(3)
            set_yogurt_offset_base_cm(cx, cy)
            self.on_read()
            say(f"yogurt offset ({dx:+.1f}, {dy:+.1f}) cm out of range -> clamped to ({cx:+.1f}, {cy:+.1f})")
        self.status.text = "running..."
        t = start_task()
        if t is not None:
            t.add_done_callback(self._done)

    def _done(self, t):
        if t.cancelled():
            self.status.text = "stopped"
        else:
            self.status.text = f"done: success={t.result()}  (press a slider / Reset to place the yogurt again)"

    def on_stop(self):
        stop_task()
        omni.timeline.get_timeline_interface().pause()


AUTO_RUN = False     # True: start the task immediately (old behaviour) instead of only opening the UI

stop_task()
_old_win = getattr(builtins, "_SO101_WIN", None)
if _old_win is not None:
    try:
        _old_win.win.destroy()
    except Exception:
        pass
try:
    builtins._SO101_WIN = PickTaskWindow()
except Exception as _e:          # e.g. no omni.ui in a headless test
    builtins._SO101_WIN = None
    print(f"[so101] UI not created: {_e}")
if AUTO_RUN:
    start_task()

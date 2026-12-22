# MMR-Concept: an agent-driven mobile manipulator demo in Isaac Sim

![The AMR with the yellow SO-101 arm and the purple KLT box, and the yogurt bottle in front of it, in Isaac Sim](docs/amrarm.png)

A conceptual example of controlling a mobile manipulator robot (MMR: an AMR
base carrying an SO-101 arm) in NVIDIA Isaac Sim from an LLM agent. The agent
([Hermes Agent](https://github.com/NousResearch/hermes-agent)) gets two skills:

- `yogurt-pick`: pick the yogurt bottle up and drop it into the KLT box on the robot.
- `amr-drive`: drive the robot base to a place ("go to the nearest table"), or forward,
  backward, turn in place.

```
Hermes Agent --(runs a terminal command)--> skills/yogurt-pick/scripts/mmr.py <cmd>
                                                  |  TCP 127.0.0.1:8226
                                                  v  Isaac Sim code server
                                   mmr_api inside Isaac Sim (isaac/so101_pick_task.py)
                                                  |
                              cuRobo planning + PhysX simulation of the MMR
```

The agent never writes code for the simulator. It runs a fixed client whose
commands map to a small JSON API (`state`, `reset_yogurt`, `start_pick`,
`result`, `places`, `start_goto`, `start_drive`, `drive_result`, `stop`, `reset_scene`). The procedure and the failure handling live in
the skill files (`skills/*/SKILL.md`), and the motion itself lives in
tested code.

## What the task does

1. Places the yogurt at an offset you choose, within X [-2, 0] cm and
   Y [-2, 0] cm of its original spot (SO-101 base frame).
2. Approaches the bottle top-down with cuRobo and closes the jaw.
3. Checks the grasp: the jaw must be blocked by the bottle with both jaws in
   contact, otherwise the result is `GRASP_FAIL`.
4. Lifts, turns the base joint to -105 deg (guarded against stalls and
   contact with the robot body), centres the bottle over the KLT's short side,
   and releases it.
5. Returns to HOME along a collision-free plan.

The Script Editor window "SO-101 Pick Task" offers the same run with sliders,
for people instead of agents.

## How the AMR drives

`mmr.py drive` writes `linearVelocity` / `angularVelocity` of the
`DifferentialController` node in the AMR's own action graph
(`/root/AMR50_v3_Advantech/differential_drive`), which commands the two drive wheels.
A small loop closes on distance and heading. Before moving, the planned path is checked
against the scene's colliders, and the drive is refused if it is blocked. Feedback and
obstacle check use simulator truth (no odometry, no lidar).

`mmr.py goto table` (or `chair`, `bar`, `door`, `window`, `start`, or an id from
`mmr.py places`) plans the route itself: PhysX overlap queries give a 5 cm occupancy grid of
the room, Dijkstra finds a path for a 0.5 m radius disc around the robot, and the robot drives
the corners of that path and turns to face the target. It never goes under a table and needs
gaps of about 1.1 m. The agent only names the place. The map comes from the simulator's
geometry, not from lidar.

The first drive disconnects those two inputs from the graph's ROS 2 twist subscriber (in
the session layer), so **the AMR no longer follows the ROS twist topic** until the stage is
reopened.

## Results (measured)

Isaac Sim 6.2.0, GUI, n = 4 runs, one each at offsets (0,0), (-1,-1), (-1,-2)
and (-2,-2) cm. No sensor noise. The task reads the true bottle pose from the
simulator (for planning and for judging success); there is no perception.

- 4 / 4 success. One run per offset, so this is a smoke test, not a success rate.
- 72.0-73.6 s per run, including about 16 s before the arm starts moving.
  The first run after starting Isaac Sim adds about 12 s of cuRobo warm-up.

## Requirements

- NVIDIA Isaac Sim 6.2.0 (tested on rc.14), with the extension
  `isaacsim.code_editor.python_server` enabled.
- [cuRobo](https://github.com/NVlabs/curobo) built for Isaac Sim's Python
  (3.12). cuRobo has its own license (NVIDIA, non-commercial); it is not
  included. Point `MMR_EXTRA_SYSPATH` at its `src` directory (plus a directory
  holding `yourdfpy` and `lxml` if Isaac Sim's Python lacks them).
- Internet access the first time the scene opens: the KLT box and the AMR's
  sensor models are loaded from NVIDIA's public Isaac 5.1 asset server.
- Hermes Agent, or any agent that can run shell commands and read a
  `SKILL.md`.

## Quick start

```bash
# 1. start Isaac Sim with the code server
./isaac-sim.sh --enable isaacsim.code_editor.python_server

# 2. tell the task where cuRobo lives
export MMR_EXTRA_SYSPATH=/path/to/curobo/src

# 3. load the task into Isaac Sim and try it by hand
python3 skills/yogurt-pick/scripts/mmr.py load
python3 skills/yogurt-pick/scripts/mmr.py reset --dx -1 --dy -1
python3 skills/yogurt-pick/scripts/mmr.py pick --wait
python3 skills/yogurt-pick/scripts/mmr.py drive --forward -0.5
python3 skills/yogurt-pick/scripts/mmr.py goto table

# 4. give the skill to Hermes Agent
cp -r skills/yogurt-pick skills/amr-drive ~/.hermes/skills/   # amr-drive uses yogurt-pick's client
export MMR_SCRIPT=$PWD/isaac/so101_pick_task.py   # the copied client cannot find it by itself
```

Except for the client-side ones, the environment variables are read by Isaac
Sim's process, so set them before launching it (step 1).

| Variable | Default | Meaning |
|---|---|---|
| `MMR_SCENE_DIR` | `scene/Sunny_2F` in this repo (needed only if you run the script from the Script Editor) | directory with the stage and cuRobo config |
| `MMR_STAGE_FILE` | `amr_arm_demo.usd` | stage file in that directory |
| `MMR_CUROBO_CFG` | `so101_workshop_curobo.yml` | cuRobo robot config |
| `MMR_EXTRA_SYSPATH` | (author's path) | extra Python paths, `:`-separated |
| `MMR_LOG_DIR` | `/workspaces/tmp` | run log and turn trace |
| `MMR_SCRIPT` | `isaac/so101_pick_task.py` in this repo | task script that `load` sends (client side) |
| `MMR_HOST` / `MMR_PORT` | `127.0.0.1` / `8226` | code server address (client side) |

## Security

The Isaac Sim code server executes any Python it receives and has no
authentication. Keep it on `127.0.0.1`; never expose the port to a network.
The fixed client restricts what *this skill* sends; it does not make the server
safe.

## Lessons learned (Isaac Sim 5.1 -> 6.2)

- **Link inertia in the wrong unit.** The SO-101 asset authors
  `physics:diagonalInertia` in kg·m², but the stage uses `metersPerUnit = 0.01`,
  so PhysX reads kg·cm²: every link inertia is 10⁴ too small. Isaac Sim 5.1
  tolerated it. In 6.2 the arm diverged when the base joint turned past about
  -40 deg, even without the bottle (joint angles grew to 1e15 deg). The task
  scales the authored inertia by 10⁴ in the session layer. With that fix the
  bare arm turns to -105 deg with at most 0.11 deg of tracking lag.
- **Except the jaw.** Scaling the jaw too made it squeeze the 1 g bottle out of
  the grasp (6/10 success). Leaving the jaw unscaled gave 7/8.
- In the GUI each `next_update` runs two 60 Hz physics steps, while headless runs
  one. The task advances its motion commands by elapsed physics steps; sending
  one command per frame made the GUI arm move at half speed.
- **Every Play leaked render products.** The AMR's camera and lidar ROS graphs
  create new ones on each Play and Stop does not remove them (132 after about
  12 plays), and the frame rate dropped. The task deactivates these graphs in the
  session layer, so **those ROS topics do not publish** while it is in use. Only
  restarting Isaac Sim clears render products that already leaked.
- **The AMR's action graph computed wheel speeds but no wheel turned.** Its
  `ArticulationController` targets `chassis_link`, while the articulation root is the
  prim above it. Isaac Sim 6.2 rejects that on every tick. The task sets `robotPath`.
- A parked AMR falls asleep in PhysX and a new wheel target does not wake it; the task
  calls `wake_up`.
- The AMR's casters have strong velocity drives (a brake) and friction 1.0. In drive mode
  the task lowers both in the session layer; otherwise turning in place is very slow.
- A pose authored in the session layer hides the poses PhysX writes to the root layer: the
  KLT box looked left behind while its physics body moved with the AMR.
- Decorative plants and spare bottles in the room are deactivated the same way
  (`DEACTIVATE_PRIMS`); floor, walls, tables and chairs stay.
- `timeline.stop()` restores pre-play transforms on the next update. Stop,
  wait a few frames, then write new poses.

## Layout

```
isaac/so101_pick_task.py          task + mmr_api + Script Editor UI (runs inside Isaac Sim)
scene/Sunny_2F/amr_arm_demo.usd   the stage, with the cuRobo config and the arm URDF
scene/AMR50/, scene/assets/       the AMR and yogurt models the stage refers to
skills/yogurt-pick/SKILL.md       the pick skill
skills/amr-drive/SKILL.md         the drive skill (uses the same client)
skills/yogurt-pick/scripts/mmr.py fixed client (Python stdlib only)
docs/amrarm.png                   the picture above
```

## Assets

`scene/` is about 243 MB. `scene/assets/yougurt_shaded.usdz` alone is 108 MB, over
GitHub's 100 MB file limit, so the binary scene files are stored with Git LFS (run
`git lfs install` before cloning). The arm's URDF
is included without its meshes, which cuRobo does not load here.

## License

MIT (see `LICENSE`) for the code and for the AMR, room and yogurt models.
The SO-101 arm model comes from the open hardware project
[TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) and stays under
Apache-2.0 (see `LICENSES/SO-ARM100-Apache-2.0.txt`). cuRobo, Isaac Sim and the assets
loaded from NVIDIA's server are not included and have their own licenses.

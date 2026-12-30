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
`result`, `places`, `start_steps`, `start_goto`, `start_drive`, `drive_result`, `stop`, `reset_scene`). The procedure and the failure handling live in
the skill files (`skills/*/SKILL.md`), and the motion itself lives in
tested code.

## Manipulating the MMR

### Picking up the yogurt

The arm picks the yogurt bottle up, drops it into the KLT box on the robot, and returns
to its home pose. A pick takes one to two minutes and works only from the robot's start
position.

Load the task from the Hermes chat (start it with `hermes chat`):

```
/yogurt-pick load the task
```

This opens the scene and a small window in Isaac Sim, "SO-101 Pick Task":

- **X and Y sliders** set where the bottle stands, from -2 to 0 cm from its original spot.
- **Read from viewport** takes the position from the scene, after you drag the bottle there
  while the simulation is stopped.
- **Reset to original** puts the bottle back.
- **Run pick task** and **Stop** start and cancel the pick.
- A status line shows what the task is doing.

You can also do the same in natural language, by asking the agent. Start with the skill's
command, for example:

```
/yogurt-pick pick up the yogurt
```

After that, plain sentences are enough:

| You say | The agent |
|---|---|
| "Pick up the yogurt" | checks that the robot is ready, runs the pick, and reports success or the reason it failed |
| "Set the yogurt offset to X -1, Y -1 cm and pick it up" | places the bottle there first, and tells you if you ask for more than the allowed range |
| "What is the robot doing?" | reports the robot's state and whether a task is running |
| "Stop" | cancels the task and pauses the simulation where it is |
| "Reset" | puts the bottle, and the robot base if it has moved, back at the start |

If the gripper misses the bottle, the agent resets it and tries once more, then reports
the failure instead of trying again.

The bottle's position comes from the simulator; there is no camera perception.

### Driving the MMR

Name a place, or say how far to move. The agent passes the place on; the program behind
the skill plans the route around the furniture. In the Hermes chat:

```
/amr-drive go to the nearest table
```

This also loads the task first if it is not loaded yet. After that, plain sentences are
enough:

| You say | The agent |
|---|---|
| "Go to the nearest table" | drives there, stops facing the table, and reports where it is |
| "Go to another table" | looks up the places it knows and picks a different one |
| "Go to the door" / "the window" / "the bar" / "a chair" | drives to the nearest one it can reach |
| "Move back half a meter", "Turn left 90 degrees" | makes that move and reports the distance or angle it measured |
| "Drive around the nearest table and come back" (繞最近的桌子一圈再回來) | drives a lap around the nearest table that has room all the way round, returns to where it was, and tells you if it had to skip a nearer table |
| "Go to the door, then around a table, then back to the start" | runs the steps in order and stops at the first that fails |
| "Go to coordinates (1.5, -2)" | drives to that point of the scene (meters), or says what is in the way and names the closest point it can reach |
| "Go back to the start" | drives back, so the robot can pick again |

If something is in the way, or there is no route wide enough, the agent says so and
the robot does not force its way through. After a pick, the robot can drive with the
bottle in its box.

The map and the robot's position come from the simulator, not from lidar or odometry.
After the first drive the AMR ignores the ROS twist topic until the scene is reopened.

## Requirements

- NVIDIA Isaac Sim 6.2.0 (tested on rc.14), with the extension
  `isaacsim.code_editor.python_server` enabled.
- [cuRobo](https://github.com/NVlabs/curobo), installed for Isaac Sim's own
  Python (3.12) by following cuRobo's instructions; tested with commit
  `ebb7170` (v0.7.7). This must work before you start:
  `/path/to/isaac-sim-6.2.0/python.sh -c "import curobo"`.
  cuRobo has its own license (NVIDIA, non-commercial) and is not included.
- Internet access the first time the scene opens: the KLT box and the AMR's
  sensor models are loaded from NVIDIA's public Isaac 5.1 asset server.
- Hermes Agent, or any agent that can run shell commands and read a
  `SKILL.md`. The skills are tested with Qwen4-35B-A3B as the backend LLM.

## Quick start

```bash
# 1. start Isaac Sim with the code server
/path/to/isaac-sim-6.2.0/isaac-sim.sh --enable isaacsim.code_editor.python_server

# 2. in a second terminal, in this repo: give the skills to Hermes Agent. Link them (do not copy), so they find this repo by themselves
ln -s "$PWD"/skills/yogurt-pick "$PWD"/skills/amr-drive ~/.hermes/skills/

# 3. start the agent
hermes chat
```

Then load the task and control the robot from the chat, as described in
[Manipulating the MMR](#manipulating-the-mmr) above.

## Security

The Isaac Sim code server executes any Python it receives and has no
authentication. Keep it on `127.0.0.1`; never expose the port to a network.
The fixed client restricts what *this skill* sends; it does not make the server
safe.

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

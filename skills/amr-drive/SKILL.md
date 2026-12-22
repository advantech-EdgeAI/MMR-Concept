---
name: amr-drive
description: Drive the MMR robot base (AMR) forward, back, turn. Use when the user asks the mobile robot, AMR or base in Isaac Sim to drive, move, go forward or backward, turn, rotate, stop, or return to its start position.
version: 0.1.0
metadata:
  hermes:
    tags: [robotics, isaac-sim, mobile-robot, simulation]
---

# AMR drive (MMR, Isaac Sim)

Drives the mobile base in a running Isaac Sim through its local code server. The
command sets the velocity inputs of the AMR's own differential-drive action graph.
The arm and the KLT box ride along. Never write Python for Isaac Sim yourself: use
the fixed client that ships with the `yogurt-pick` skill, installed next to this one.
It prints one JSON object and exits 0 if the command was accepted, 1 if not.

```
python3 ${HERMES_SKILL_DIR}/../yogurt-pick/scripts/mmr.py status
python3 ${HERMES_SKILL_DIR}/../yogurt-pick/scripts/mmr.py load
python3 ${HERMES_SKILL_DIR}/../yogurt-pick/scripts/mmr.py drive --forward <m>
python3 ${HERMES_SKILL_DIR}/../yogurt-pick/scripts/mmr.py drive --turn <deg>
python3 ${HERMES_SKILL_DIR}/../yogurt-pick/scripts/mmr.py stop
python3 ${HERMES_SKILL_DIR}/../yogurt-pick/scripts/mmr.py home
```

Hermes fills in `${HERMES_SKILL_DIR}`. If you see it literally, use the directory
that contains this file.

## Commands

- `--forward`: meters along the robot's heading, negative = backward. At most 3 per command.
- `--turn`: degrees in place, positive = left (counter-clockwise), negative = right.
  At most 180 per command.
- With both, the robot turns first and then goes straight. For "go forward, then
  turn", send two commands.
- `drive` returns when the robot has stopped (roughly 10-40 s). Always read
  `success`, not only `ok`.
- `amr` in every reply is the measured displacement from the start pose:
  `forward_m`, `left_m`, `turn_deg`, `at_start`.

## Procedure

1. `status`. If it says `mmr_api not loaded` or `stage_loaded` is false, run `load`
   once. If `task_running` is true, report that and do not start a drive.
2. Send the `drive` command(s) the user asked for, one at a time. Stop the sequence
   if one has `"success": false`.
3. Report the measured displacement (`amr`), not the requested one.

## Results

| `reason` | Meaning | What to do |
|---|---|---|
| `OK` | within about 1 cm / 1 deg of the target | report |
| `BLOCKED` | something is in the way (`blocked_by`). With `"moved": false` the whole path was checked first and the robot did not move; `clear_forward_m` / `clear_turn_deg` say how far it is free | report the obstacle and the free distance; do not pick another route unless asked |
| `STALLED`, `ARM_DETACHED`, `ERROR` | motion failed | report; do not retry |
| `CANCELLED`, `ABORT` | stopped by `stop` or by the user in the GUI | report |

At the start pose the yogurt bottle stands about 5 cm in front of the robot, so
driving forward from there is `BLOCKED`. Backward is free.

## Notes

- `stop` cancels the drive and pauses the simulation where it is.
- `home` puts the robot, the arm and the yogurt back at their start poses instantly
  (a simulation reset, not a drive). Tell the user when you use it.
- The yogurt pick works only at the start pose and is refused elsewhere. After a pick
  the robot can drive with the bottle in its box.
- Driving feedback is the simulator's true pose, and the obstacle check uses the
  simulator's geometry; a real robot would use odometry and lidar.

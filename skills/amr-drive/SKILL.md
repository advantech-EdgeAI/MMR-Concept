---
name: amr-drive
description: Drive the MMR robot base (AMR) to a place, or forward, back, turn. Use when the user asks the mobile robot, AMR or base in Isaac Sim to go to a table, chair, bar, door, window or its start position, or to drive, move, turn, rotate or stop.
version: 0.2.0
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
python3 ${HERMES_SKILL_DIR}/../yogurt-pick/scripts/mmr.py places
python3 ${HERMES_SKILL_DIR}/../yogurt-pick/scripts/mmr.py goto <place>
python3 ${HERMES_SKILL_DIR}/../yogurt-pick/scripts/mmr.py wait
python3 ${HERMES_SKILL_DIR}/../yogurt-pick/scripts/mmr.py drive --forward <m>
python3 ${HERMES_SKILL_DIR}/../yogurt-pick/scripts/mmr.py drive --turn <deg>
python3 ${HERMES_SKILL_DIR}/../yogurt-pick/scripts/mmr.py stop
python3 ${HERMES_SKILL_DIR}/../yogurt-pick/scripts/mmr.py home
```

Hermes fills in `${HERMES_SKILL_DIR}`. If you see it literally, use the directory
that contains this file.

## Going to a place

Use `goto` whenever the user names a destination. The program plans a route around
the furniture, drives it, and stops facing the target. Do not compute a route from
`drive` commands yourself.

| User says | Command |
|---|---|
| "go to the nearest table" | `goto table` |
| "go to a chair / the bar / the door / the window" | `goto chair` / `goto bar` / `goto door` / `goto window` |
| "go to table 3" | `goto table_3` |
| "go to another table", "the farthest table", "the table on the left" | `places`, choose the id, `goto <id>` |
| "go back", "return to the start" | `goto start` (drives there; `home` would teleport) |

- `places` lists ids nearest first, with `distance_m` (robot centre to the edge of the
  place, straight line) and `bearing_deg` (0 = ahead, positive = left, +-180 = behind).
  Ids are fixed: `table_1` stays the same table when the robot moves. Chairs are listed
  only with `places --kind chair`. "Another" place = an id other than the `place` in the
  last `goto` reply.
- A bare kind means its nearest reachable one, so `goto table` next to a table stays there.
- If the user asks for something that is not in the list, say so and offer the kinds.
- After success, `place` is where the robot is and `gap_m` its distance (robot centre to
  the target; about 0.5-0.7 is normal, tables ringed by chairs are farther).
- A long trip can outlast the command. If the reply has `"status": "running"`, run `wait`
  until `status` is `done`. Do not send `goto` again. Give the terminal call a timeout of
  at least 120 s.

## Commands

- `--forward`: meters along the robot's heading, negative = backward. At most 3 per command.
- `--turn`: degrees in place, positive = left (counter-clockwise), negative = right.
  At most 180 per command.
- With both `--forward` and `--turn`, the robot turns first and then goes straight. For "go forward, then
  turn", send two commands.
- `drive` returns when the robot has stopped (roughly 10-40 s). Always read
  `success`, not only `ok`.
- `amr` in every reply is the measured displacement from the start pose:
  `forward_m`, `left_m`, `turn_deg`, `at_start`.

## Procedure

1. `status`. If it says `mmr_api not loaded` or `stage_loaded` is false, run `load`
   once. If `task_running` is true, report that and do not start a drive.
2. Send the `goto` or `drive` command(s) the user asked for, one at a time. Stop the sequence
   if one has `"success": false`.
3. Report the measured displacement (`amr`), not the requested one.

## Results

| `reason` | Meaning | What to do |
|---|---|---|
| `OK` | within about 1 cm / 1 deg of the target | report |
| `BLOCKED` | something is in the way (`blocked_by`). With `"moved": false` the whole path was checked first and the robot did not move; `clear_forward_m` / `clear_turn_deg` say how far it is free | report the obstacle and the free distance; do not pick another route unless asked |
| `UNREACHABLE` | no route with enough room (the robot needs a gap of about 1.1 m) | report; offer another place |
| `STALLED`, `ARM_DETACHED`, `ERROR` | motion failed | report; do not retry |
| `CANCELLED`, `ABORT` | stopped by `stop` or by the user in the GUI | report |

At the start pose the yogurt bottle stands about 5 cm in front of the robot, so
`drive --forward` from there is `BLOCKED`. Backward is free, and `goto` backs out by itself.

## Notes

- `stop` cancels the drive and pauses the simulation where it is.
- `home` puts the robot, the arm and the yogurt back at their start poses instantly
  (a simulation reset, not a drive). Tell the user when you use it.
- The yogurt pick works only at the start pose and is refused elsewhere; `goto start` is
  enough to pick again if the bottle still stands there. After a pick
  the robot can drive with the bottle in its box.
- Driving feedback is the simulator's true pose, and the obstacle check uses the
  simulator's geometry; a real robot would use odometry and lidar.

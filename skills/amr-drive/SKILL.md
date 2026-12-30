---
name: amr-drive
description: Drive the MMR robot base (AMR) to or around a place, or move/turn. Use when the user asks the mobile robot, AMR or base in Isaac Sim to go to a table, chair, bar, door, window or its start position, to circle or drive around something, to come back, or to drive, move, curve, turn, rotate or stop.
version: 0.3.0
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
python3 ${HERMES_SKILL_DIR}/../yogurt-pick/scripts/mmr.py circle <place> --back
python3 ${HERMES_SKILL_DIR}/../yogurt-pick/scripts/mmr.py do "<step>" "<step>"
python3 ${HERMES_SKILL_DIR}/../yogurt-pick/scripts/mmr.py wait
python3 ${HERMES_SKILL_DIR}/../yogurt-pick/scripts/mmr.py drive --forward <m>
python3 ${HERMES_SKILL_DIR}/../yogurt-pick/scripts/mmr.py drive --turn <deg>
python3 ${HERMES_SKILL_DIR}/../yogurt-pick/scripts/mmr.py arc --angle <deg> --radius <m>
python3 ${HERMES_SKILL_DIR}/../yogurt-pick/scripts/mmr.py stop
python3 ${HERMES_SKILL_DIR}/../yogurt-pick/scripts/mmr.py home
```

Hermes fills in `${HERMES_SKILL_DIR}`. If you see it literally, use the directory
that contains this file.

## Choose ONE command

Find the user's request here and run that one command. The program plans the route, avoids
the furniture and drives. Never work out a route, a lap or a way back yourself from `drive`
commands.

| User says | Command |
|---|---|
| "go to the nearest table", 去最近的桌子 | `goto table` |
| "go to a chair / the bar / the door / the window" | `goto chair` / `goto bar` / `goto door` / `goto window` |
| "go to table 3" | `goto table_3` |
| "go to another table", "the farthest table", "the table on the left" | `places`, choose the id, `goto <id>` |
| "drive around the nearest table", 繞最近的桌子一圈 | `circle table` |
| "go around the nearest table and come back", 繞最近的桌子一圈再回來 | `circle table --back` |
| "two laps around table 3, clockwise", 順時針繞桌子3兩圈 | `circle table_3 --laps 2 --dir clockwise` |
| "go to coordinates (1.5, -2)", 停在座標 (1.5m, -2m) | `goto --x 1.5 --y -2` (add `--heading 90` only if the user gives a direction) |
| "go back to where you were", 回到剛才的位置 | `goto back` |
| "go back to the start", 回起點 | `goto start` (drives there; `home` would teleport) |
| "go to the door, then around a table, then to the start" | `do "goto door" "circle table" "goto start"` |
| "back up half a meter" | `drive --forward -0.5` |
| "turn left", "turn around", 原地轉一圈 | `drive --turn 90`, `drive --turn 180`, `do "drive --turn 180" "drive --turn 180"` |
| "drive a curve to the left" / "drive in a circle" (around nothing) | `arc --angle 90` / `arc --angle 360` |

- 繞桌子 / "around the table" means `circle`: the robot drives around it. 原地轉 / "spin" means
  `drive --turn`: it turns on the spot.
- Several actions in one request: one `do`, with each step in quotes and written like the command.
  It checks all steps first and stops at the first one that fails. `goto back` inside `do`
  returns to where the robot was before the `do`.

## Places

- `places` lists ids nearest first, with `distance_m` (robot centre to the edge of the
  place, straight line) and `bearing_deg` (0 = ahead, positive = left, +-180 = behind).
  Ids are fixed: `table_1` stays the same table when the robot moves. Chairs are listed
  only with `places --kind chair`. "Another" place = an id other than the `place` in the
  last `goto` reply.
- A bare kind means its nearest reachable one, so `goto table` next to a table stays there.
- If the user asks for something that is not in the list, say so and offer the kinds.
- Raw world coordinates ("park at (3.0, 2.42)") are out: the client reports the AMR only
  as start-pose displacement (`forward_m`, `left_m`, `turn_deg`) and never its world
  position, and `goto` takes named place ids only — so an absolute point can be neither
  aimed at nor verified. Offer a named place near it, or a turn+forward approximation
  from the start pose, clearly marked approximate.
- After success, `place` is where the robot is and `gap_m` its distance (robot centre to
  the target; about 0.5-0.7 is normal, tables ringed by chairs are farther).
- `circle table` takes the nearest table with room all the way round. If the reply lists tables
  in `skipped_no_room`, tell the user: those are nearer, but the robot does not fit around them.
  `place` is the table it circled.

## Coordinates

`goto --x <m> --y <m>` uses the scene coordinates shown in Isaac Sim, in meters. The robot starts at
about (0, 0) heading 0 = +X; +Y is to its left. `amr` in every reply has the current `x_m`, `y_m` and
`heading_deg`. If the robot cannot stand at that point, it does not move: `reason` is `UNREACHABLE`,
`obstacle` and `obstacle_distance_m` say why, and `nearest_free` is the closest point it can reach. Tell the user and
ask before going there instead.

## Long trips

Laps and long trips take 1-5 minutes. Give the terminal call a timeout of at least 120 s. If the
reply has `"status": "running"`, that is normal: run `wait`, again and again, until `status` is
`done`. Do not send the movement command again.

## Commands

- `--forward`: meters along the robot's heading, negative = backward. At most 3 per command.
- `--turn`: degrees in place, positive = left (counter-clockwise), negative = right.
  At most 180 per command.
- With both `--forward` and `--turn`, the robot turns first and then goes straight. For "go forward, then
  turn": `do "drive --forward 1" "drive --turn 90"`.
- `arc`: a curve driven forward. `--angle` up to 360, positive = to the left; `--radius` 0.3 to 5 m
  (default 1).
- `circle`: `--laps` 1 to 5; `--dir clockwise` or `counterclockwise` (seen from above), only if the user
  says so; `--back` returns to where the robot was before the lap.
- `drive` returns when the robot has stopped (roughly 10-40 s). Always read
  `success`, not only `ok`.
- `amr` in every reply is the measured displacement from the start pose:
  `forward_m`, `left_m`, `turn_deg`, `at_start`.

## Procedure

1. `status`. If it says `mmr_api not loaded` or `stage_loaded` is false, run `load`
   once. If `task_running` is true, report that and do not start a drive.
2. Run the one command from the table above. While `status` is `running`, run `wait`.
3. Read `success`. For `do` and `circle --back`, `steps` has the result of each step, and
   `failed_step` says which one failed; the steps after it did not run.
4. Report what was done (`place`, laps) and the measured displacement (`amr`), not the requested one.

## Results

| `reason` | Meaning | What to do |
|---|---|---|
| `OK` | within about 1 cm / 1 deg of the target | report |
| `BLOCKED` | something is in the way (`blocked_by`). With `"moved": false` the whole path was checked first and the robot did not move; `clear_forward_m` / `clear_turn_deg` say how far it is free | report the obstacle and the free distance; do not pick another route unless asked |
| `UNREACHABLE` | no route with enough room (the robot needs a gap of about 1.1 m) | report; offer another place |
| `NO_ROOM` | the robot does not fit all the way around that place (it stands at a wall, for example); it did not move | report; offer a table from `can_circle` |
| `STALLED`, `ARM_DETACHED`, `ERROR` | motion failed | report; do not retry |
| `CANCELLED`, `ABORT` | stopped by `stop` or by the user in the GUI | report |

At the start pose the yogurt bottle stands about 5 cm in front of the robot, so
`drive --forward` from there is `BLOCKED`. Backward is free, and `goto` backs out by itself.

## Notes

- `stop` cancels the drive and pauses the simulation where it is. The next movement
  command (`drive`/`goto`/`circle`) resumes playback by itself — there is no separate
  resume command; `status` shows `timeline: paused` until then.
- A user message arriving mid-drive makes the terminal yield the running command to the
  background. Never re-send the motion command: send `stop` first (the robot keeps moving
  until it is cancelled), then wait for the backgrounded process to exit. Its `CANCELLED`
  reply still carries the measured `amr`, so you know where the robot stopped before
  planning the next step. A terse interrupt ("stop", "不") is ambiguous — cancel vs.
  redirect — so after stopping, confirm the user's intent before resuming.
- `home` puts the robot, the arm and the yogurt back at their start poses instantly
  (a simulation reset, not a drive). Tell the user when you use it.
- The yogurt pick works only at the start pose and is refused elsewhere; `goto start` is
  enough to pick again if the bottle still stands there. After a pick
  the robot can drive with the bottle in its box.
- Driving feedback is the simulator's true pose, and the obstacle check uses the
  simulator's geometry; a real robot would use odometry and lidar.

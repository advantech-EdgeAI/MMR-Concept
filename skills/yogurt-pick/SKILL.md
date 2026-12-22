---
name: yogurt-pick
description: Control the MMR yogurt robot (status, reset, pick, stop). Use when the user asks for the robot's state, asks it to pick up, fetch or put away the yogurt, or to reset or move the yogurt. The SO-101 arm on the mobile manipulator in Isaac Sim drops the bottle into the KLT box.
version: 0.1.0
metadata:
  hermes:
    tags: [robotics, isaac-sim, manipulation, simulation]
---

# Yogurt pick (MMR, Isaac Sim)

Controls a running Isaac Sim instance through its local code server. You never
write Python for Isaac Sim yourself: every action goes through the fixed client
`scripts/mmr.py`, which prints exactly one JSON object and exits 0 when the
command worked (`"ok": true`) or 1 when it did not.

```
python3 ${HERMES_SKILL_DIR}/scripts/mmr.py status
python3 ${HERMES_SKILL_DIR}/scripts/mmr.py load
python3 ${HERMES_SKILL_DIR}/scripts/mmr.py reset --dx <cm> --dy <cm>
python3 ${HERMES_SKILL_DIR}/scripts/mmr.py pick --wait
python3 ${HERMES_SKILL_DIR}/scripts/mmr.py result
python3 ${HERMES_SKILL_DIR}/scripts/mmr.py stop
python3 ${HERMES_SKILL_DIR}/scripts/mmr.py home
```

Hermes fills in `${HERMES_SKILL_DIR}`. If you see it literally, use the directory
that contains this file.

## Preconditions

- Isaac Sim is open with the extension `isaacsim.code_editor.python_server`
  (default `127.0.0.1:8226`; override with `MMR_HOST` / `MMR_PORT`).
- `status` returns `"ok": true` and `"stage_loaded": true`. If it says
  `mmr_api not loaded`, run `load` once (it may take a minute; the first run
  after loading also warms up the motion planner).
- If a command answers `did not answer within ... s (busy ...)`, Isaac Sim is
  loading or computing. Wait ~30 s and try `status` again; do not start a
  second task.

## Procedure

1. `status`. Stop if `task_running` is true: report that a task is in progress
   and offer `result` (or `stop` if the user wants to cancel).
2. Place the yogurt if the user asked for a position, or to start from a known
   state: `reset --dx X --dy Y`. Offsets are in cm in the arm base frame,
   relative to the yogurt's original spot. Allowed: X in [-2, 0], Y in [-2, 0]
   (`offset_range_cm` in `status`). Values outside are clamped and the reply
   has `"clamped": true`: tell the user. Without a request use `--dx 0 --dy 0`.
3. `pick --wait`. Takes about 1-2 minutes. The reply contains
   `success`, `reason`, `duration_s`, `bottle_world`.
4. Report to the user in one or two sentences: success or failure, the reason
   code, and the duration.

## Failure handling

| `reason`     | Meaning                                             | What to do |
|--------------|-----------------------------------------------------|------------|
| `OK`         | bottle is inside the KLT, arm back at HOME          | report success |
| `GRASP_FAIL` | jaw closed but did not hold the bottle (often it tipped over) | `reset` to the same offset, `pick --wait` once more. If it fails again, stop and report. |
| `PLAN_FAIL`  | the motion planner found no path                    | `reset --dx 0 --dy 0`, retry once; then report |
| `TURN_GUARD` | arm stalled or touched the robot body while turning | do not retry; report and suggest a different yogurt offset |
| `NOT_IN_KLT` | released, but the bottle ended outside the box      | report; one retry from `reset` is acceptable |
| `CANCELLED`, `ABORT`, `ERROR` | stopped by a user/timeline action or an exception | report the `messages_tail` lines; do not retry automatically |

Never retry more than once per user request. Never call `pick` while
`task_running` is true. `stop` pauses the simulation where it is; `home` stops
the timeline, which returns the arm, the AMR and the yogurt to their authored poses.

## Notes

- Success is judged by the simulator from the true bottle pose (a scoring
  shortcut a real robot would not have).
- This skill covers only the arm's pick-and-place. To drive the robot base, use the
  `amr-drive` skill.
- The pick works only with the AMR at its start pose and is refused elsewhere.
  `reset` and `home` put the AMR back there (a simulation reset, not a drive).

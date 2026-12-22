#!/usr/bin/env python3
"""mmr.py - fixed command-line client for the MMR-Concept demo.

Talks to Isaac Sim's code server (extension isaacsim.code_editor.python_server)
and only ever sends a fixed set of calls into the `mmr_api` object that
isaac/so101_pick_task.py installs inside Isaac Sim. Every command prints one
JSON object on stdout and exits 0 on success, 1 on error.

  mmr.py status
  mmr.py load [--script PATH]          load / reload the task script into Isaac Sim
  mmr.py reset [--dx CM] [--dy CM]     place the yogurt (offset from its original pose)
  mmr.py pick [--wait] [--timeout S]   start the pick-and-place task
  mmr.py result                        result of the current / last run
  mmr.py drive [--forward M] [--turn DEG]   drive the AMR: turn (+ = left), then straight (+ = forward)
  mmr.py places [--kind KIND]          places `goto` accepts, nearest first (chairs: --kind chair)
  mmr.py goto PLACE                    drive to a place id, a kind (nearest one) or `start`
  mmr.py wait                          wait for the running drive / goto, then print its result
  mmr.py stop                          cancel the running task, pause the sim
  mmr.py home                          reset the scene (arm back to HOME, AMR back to its start)

Environment: MMR_HOST (default 127.0.0.1), MMR_PORT (default 8226).
Standard library only.
"""
import argparse
import json
import os
import socket
import sys
import time

HOST = os.environ.get("MMR_HOST", "127.0.0.1")
PORT = int(os.environ.get("MMR_PORT", "8226"))
DEFAULT_SCRIPT = os.path.abspath(os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", "..", "isaac", "so101_pick_task.py"))


class KitError(RuntimeError):
    pass


class KitBusy(KitError):
    """The code server accepted the connection but did not answer in time.
    Isaac Sim runs it on its main thread, so this happens while the app is busy
    (stage loading, PhysX parsing a large scene, cuRobo warm-up)."""


def kit_exec(code, timeout=60.0):
    """Send code to the Kit code server; return its stdout. Raises KitError."""
    try:
        s = socket.create_connection((HOST, PORT), timeout=timeout)
    except OSError as e:
        raise KitError(f"cannot reach Isaac Sim code server at {HOST}:{PORT} ({e}); "
                       "is Isaac Sim running with isaacsim.code_editor.python_server enabled?")
    try:
        with s:
            s.sendall(code.encode())
            s.shutdown(socket.SHUT_WR)
            buf = b""
            while True:
                d = s.recv(65536)
                if not d:
                    break
                buf += d
    except socket.timeout:
        raise KitBusy(f"Isaac Sim did not answer within {timeout:.0f} s (busy: loading or computing)")
    except OSError as e:
        raise KitError(f"connection to {HOST}:{PORT} failed ({e})")
    try:
        r = json.loads(buf.decode())
    except ValueError:
        raise KitError(f"unexpected reply from code server: {buf[:200]!r}")
    if r.get("status") != "ok":
        tb = "".join(r.get("traceback", []))
        raise KitError(tb[-1500:] or r.get("output", "") or "code server returned an error")
    return r.get("output", "")


def api(call, timeout=60.0):
    """Call mmr_api.<call> inside Isaac Sim and return the decoded dict."""
    code = ("import builtins, json\n"
            "_a = getattr(builtins, 'mmr_api', None)\n"
            "print('@@MMR@@' + json.dumps(_a." + call + " if _a is not None else "
            "{'ok': False, 'error': 'mmr_api not loaded: run `mmr.py load`'}))\n")
    out = kit_exec(code, timeout)
    for line in out.splitlines()[::-1]:
        if line.startswith("@@MMR@@"):
            return json.loads(line[len("@@MMR@@"):])
    raise KitError(f"no API reply in output: {out[-300:]!r}")


def wait_until(pred, timeout, poll):
    """Call pred() until it returns non-None; a busy server just means 'not yet'."""
    t0 = time.time()
    while True:
        try:
            r = pred()
        except KitBusy:
            r = None
        if r is not None:
            return r
        if time.time() - t0 > timeout:
            return None
        time.sleep(poll)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    p = sub.add_parser("load")
    p.add_argument("--script", default=os.environ.get("MMR_SCRIPT", DEFAULT_SCRIPT))
    p.add_argument("--timeout", type=float, default=1800.0)
    p = sub.add_parser("reset")
    p.add_argument("--dx", type=float, default=0.0, help="cm, SO-101 base frame")
    p.add_argument("--dy", type=float, default=0.0, help="cm, SO-101 base frame")
    p = sub.add_parser("pick")
    p.add_argument("--wait", action="store_true", help="block until the run finishes")
    p.add_argument("--timeout", type=float, default=900.0)
    p.add_argument("--poll", type=float, default=5.0)
    p = sub.add_parser("drive")
    p.add_argument("--forward", type=float, default=0.0, help="m, negative = backward")
    p.add_argument("--turn", type=float, default=0.0, help="deg, positive = left, done before the straight part")
    p.add_argument("--timeout", type=float, default=120.0)
    p = sub.add_parser("places")
    p.add_argument("--kind", default=None)
    p = sub.add_parser("goto")
    p.add_argument("place", nargs="+", help="e.g. table, table_3, chair, bar, door, window, start")
    p.add_argument("--timeout", type=float, default=100.0)
    p = sub.add_parser("wait")
    p.add_argument("--timeout", type=float, default=100.0)
    sub.add_parser("result")
    sub.add_parser("stop")
    sub.add_parser("home")
    a = ap.parse_args(argv)

    try:
        if a.cmd == "status":
            r = api("state()")
        elif a.cmd == "load":
            path = os.path.abspath(a.script)
            if not os.path.isfile(path):
                raise KitError(f"script not found: {path}")
            # The server is silent while the stage opens: ~30 s, but many minutes the first time on a
            # machine, when Isaac Sim fills its shader and collision-mesh caches. Busy means "keep waiting".
            print("loading; the first time on a machine this can take many minutes", file=sys.stderr)
            try:
                kit_exec(f"_MMR_SCRIPT_PATH = {path!r}\nexec(open({path!r}).read(), globals())\n", timeout=180.0)
            except KitBusy:
                pass            # still running in Isaac Sim; state() answers once it is done
            r = wait_until(lambda: (lambda s: s if s.get("stage_loaded") else None)(api("state()")), a.timeout, 3)
            r = r or {"ok": False, "error": f"stage not ready after {a.timeout:.0f} s",
                      "hint": "if Isaac Sim is still busy (high CPU), wait and run `mmr.py load` again"}
            if r.get("ok"):
                # also when the stage was already open; a missing viewport is not a load failure
                cam = wait_until(lambda: api("show_demo_camera()"), a.timeout, 3) or {"error": "Isaac Sim stayed busy"}
                r["camera"] = cam.get("camera")
                if not cam.get("ok"):
                    r["camera_warning"] = cam.get("error")
            r["script"] = path
        elif a.cmd == "reset":
            r = api(f"reset_yogurt({a.dx!r}, {a.dy!r})")
            if r.get("ok"):
                done = wait_until(lambda: (lambda s: s if not s.get("reset_pending") else None)(api("state()")), 30, 0.5)
                r["yogurt_offset_cm"] = (done or {}).get("yogurt_offset_cm")
                r.pop("pending", None)
        elif a.cmd == "pick":
            r = api("start_pick()")
            if r.get("ok") and a.wait:
                rid = r["run_id"]
                res = wait_until(lambda: (lambda x: x if x.get("run_id", rid) != rid or x.get("status") == "done" else None)(api("result()")),
                                 a.timeout, a.poll)
                if res and res.get("run_id", rid) != rid:
                    res = {"ok": False, "error": f"run {rid} was superseded: run {res['run_id']} was started "
                                                 "(GUI button?)", "run_id": rid}
                r = res or {"ok": False, "error": f"timeout after {a.timeout:.0f} s", "run_id": rid,
                            "hint": "check `mmr.py result`, or `mmr.py stop`"}
        elif a.cmd == "places":
            r = api(f"places({a.kind!r})")
        elif a.cmd in ("drive", "goto", "wait"):
            r = {"ok": True}
            if a.cmd == "drive":
                r = api(f"start_drive({a.forward!r}, {a.turn!r})")
            elif a.cmd == "goto":
                r = api(f"start_goto({' '.join(a.place)!r})")
            if r.get("ok"):
                r = (wait_until(lambda: (lambda x: x if x.get("status") != "running" else None)(api("drive_result()")),
                                a.timeout, 1.0)
                     or {**api("drive_result()"), "hint": "still driving: run `mmr.py wait`, or `mmr.py stop`"})
        elif a.cmd == "result":
            r = api("result()")
        elif a.cmd == "stop":
            r = api("stop()")
        elif a.cmd == "home":
            r = api("reset_scene()")
    except KitError as e:
        r = {"ok": False, "error": str(e)}
    print(json.dumps(r))
    return 0 if r.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())

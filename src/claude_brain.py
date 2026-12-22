"""Use Claude to reason: inspect an image, choose a tool, execute it, return the result, and repeat until done.

Invoke Claude Code through `claude -p`, using the existing login without an API key.
Disable all built-in Claude tools (file access, shell commands, etc.). Claude can only reply with JSON selecting an action from TOOLS.
"""
import base64, json, shutil, subprocess, tempfile
from pathlib import Path

PROMPT = """Control a desktop robot arm to complete the user task. The table contains cubes with 0.02 m sides.
Units are meters and degrees. The base is the origin; x points forward, y left, z up, and the table is at z=0.

Reply with exactly one JSON object and nothing else:
{"say": "One English sentence explaining what you see and why you chose this step", "tool": "tool name", "args": {parameters}}
After execution, the program returns the actual result; then choose the next step. Do not guess results.

Tools:
- find {"color": "red"}: Retract the arm and find cubes with the overhead camera. Omit color to find all cubes. Return id, color, x, y, yaw, size, and reachable for each cube.
  Only topmost cubes are visible. Positions assume cubes rest on the table; stacked cubes have position errors and overestimated sizes.
  Each find invalidates all previous IDs.
- align {"id": "b1"}: Align the wrist camera with a cube on the table and return precise x, y, yaw. The gripper must be empty.
  Before stacking on a cube, align it and use the returned x, y, yaw for placement.
- pick {"id": "b1"}: Pick up a cube on the table (alignment is automatic). Cannot pick stacked or covered cubes.
- place {"x": 0.2, "y": 0.05, "z": 0, "yaw": 0}: Place the held cube. z is the support height: table 0, one cube 0.02, two cubes 0.04.
  The horizontal distance from (0.0388, 0) must be 0.13-0.22 to be reachable. When placing on the table, keep centers at least 0.045 from other cubes to avoid gripper collisions.
- look {"cam": "global_cam"}: Capture an image. global_cam is the overhead view; wrist_cam is the gripper view.
- done {"success": true, "summary": "Result summary"}: Finish. Verify the result with find or look before declaring success.
  If the task is impossible or repeatedly fails, set success=false and explain why. Do not claim success."""


class Claude:
    """A persistent claude -p conversation"""
    def __init__(self, model, prompt=PROMPT):
        exe = shutil.which("claude")
        if not exe: raise SystemExit("claude command not found; install Claude Code and log in first")
        self.log = tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace")
        self.p = subprocess.Popen(
            [exe, "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
             "--model", model, "--effort", "low", "--system-prompt", prompt,
             "--tools", "", "--safe-mode", "--strict-mcp-config", "--no-session-persistence"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, encoding="utf-8", cwd=tempfile.gettempdir())
        self.cost = 0.0

    def ask(self, text, image=None):
        content = [{"type": "text", "text": text}]
        if image:
            data = base64.b64encode(Path(image).read_bytes()).decode()
            content.insert(0, {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}})
        try:
            self.p.stdin.write(json.dumps({"type": "user", "message": {"role": "user", "content": content}}) + "\n")
            self.p.stdin.flush()
        except OSError: pass                    # Process exited; report the error below
        for line in self.p.stdout:
            try: msg = json.loads(line)
            except ValueError: continue
            if msg.get("type") == "result":
                self.cost = msg.get("total_cost_usd") or self.cost
                if msg.get("is_error"): raise RuntimeError(f"Claude error:{msg.get('result') or msg.get('subtype')}")
                return msg.get("result") or ""
        self.log.seek(0); raise RuntimeError(f"claude exited unexpectedly:{self.log.read()[-500:]}")

    def close(self):
        try: self.p.stdin.close(); self.p.wait(10)
        except (OSError, subprocess.TimeoutExpired): self.p.kill()


def parse(reply):
    a = json.JSONDecoder().raw_decode(reply[reply.index("{"):])[0]
    if not isinstance(a.get("args", {}), dict): raise ValueError("args must be an object")
    return a.get("say", ""), a["tool"], a.get("args", {})


class Tools:
    """All actions available to Claude. Return (result, image path or None)"""
    def __init__(self, robot): self.r, self.objs, self.n = robot, {}, 0

    def call(self, tool, args):
        if tool not in ("find", "align", "pick", "place", "look"): raise ValueError(f"Unknown tool {tool}")
        return getattr(self, tool)(**args)

    def _obj(self, id):
        if id not in self.objs: raise ValueError(f"Unknown or expired ID {id}; run find again")
        return self.objs[id]

    def find(self, color=""):
        self.r.home(); self.objs, out = {}, []
        for o in self.r.find(f"{color} cube"):
            self.n += 1; self.objs[f"b{self.n}"] = o
            out.append({"id": f"b{self.n}", "color": o["color"], **self.r.measure(o)})
        return out, None

    def align(self, id):
        o = self._obj(id)
        if self.r.state()["holding"]: raise ValueError("Cannot align while the gripper holds an object")
        return self.r.align(o) or "Failure: unreachable or alignment failed", None

    def pick(self, id):
        o = self._obj(id)
        if self.r.state()["holding"]: raise ValueError("The gripper is already holding an object; place it first")
        ok, msg = self.r.pick(o); self.objs.pop(id)
        return {"ok": ok, "msg": msg}, None

    def place(self, x, y, z=0.0, yaw=0.0):
        x, y, z, yaw = map(float, (x, y, z, yaw))
        if not (abs(x) < 0.5 and abs(y) < 0.5 and 0 <= z <= 0.1): raise ValueError("Coordinates out of range")
        ok, msg = self.r.place(x, y, z, yaw)
        return {"ok": ok, "msg": msg}, None

    def look(self, cam="global_cam"):
        if cam not in ("global_cam", "wrist_cam"): raise ValueError("cam must be global_cam or wrist_cam")
        if cam == "global_cam": self.r.home()
        return "See attached image", self.r.look("claude_look", cam)


def run_task(robot, task, model="sonnet", max_steps=40, tools=None, prompt=PROMPT):
    """Return (Claude success verdict, explanation). Other tasks such as screw_nut.py can provide custom tools and prompts"""
    brain, tools = Claude(model, prompt), tools or Tools(robot)
    try:
        text, image = f"Task: {task}\nThe attachment shows the current overhead view.", (robot.look("claude_look") if robot else tools.look()[1])
        shots = 0
        for i in range(1, max_steps + 1):
            if image: shots += 1; print(f"\n    >> Sending image {shots} to Claude:{Path(image).name}", flush=True)
            reply = brain.ask(text, image); image = None
            try:
                say, tool, args = parse(reply)
                print(f"\n[{i}] Claude:{say}\n    Calling {tool} {json.dumps(args, ensure_ascii=False)}", flush=True)
                if tool == "done": return args.get("success") is True, args.get("summary", "")
                result, image = tools.call(tool, args)
            except (ValueError, KeyError, TypeError, AttributeError) as e: result = f"Error:{e}"
            text = json.dumps(result, ensure_ascii=False); print(f"    Returning to Claude:{text}", flush=True)
        return False, f"Stopped after exceeding {max_steps} steps"
    finally:
        brain.close(); print(f"\nEstimated Claude usage at API rates: ${brain.cost:.3f} (subscribers use their plan allowance)")

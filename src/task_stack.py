"""Example task: stack three cubes, blue at the bottom, red in the middle, and green on top. Check each step and stop on failure.
python src/task_stack.py --view --slow 1 --seed 0

With --task, Claude plans and calls tools instead of following the fixed steps above:
python src/task_stack.py --view --seed 3 --task "Put the red cube on the blue cube, then the green cube on the red cube"
"""
import argparse
from robot_tools import Robot


def stack(robot):
    blue = robot.find("blue cube")
    if not blue: return "Blue cube not found"
    base = robot.align(blue[0])                 # Locate the base precisely with the wrist camera; place both remaining cubes here
    robot.home()
    if base is None: return "Could not align with the blue cube"
    for color, z in (("red", 0.02), ("green", 0.04)):
        obj = robot.find(f"{color} cube")
        if not obj: return f"Could not find {color}"
        for act, (ok, msg) in (("Pick", robot.pick(obj[0])), ("Place", robot.place(base["x"], base["y"], z, base["yaw"]))):
            if not ok: return f"{act} {color} failed:{msg}"
        robot.home()
    top = robot.find("cube")                    # After stacking, only the top green cube is visible from above
    return "Success" if [o["color"] for o in top] == ["green"] else f"Unexpected result; visible colors: {[o['color'] for o in top]}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--view", action="store_true")
    ap.add_argument("--slow", type=float, default=1); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--task", help="Describe the task in one sentence for Claude to plan")
    ap.add_argument("--model", default="sonnet", help="Claude model for --task: sonnet / opus / haiku")
    ap.add_argument("--yolo", default="cube_seg.pt", help="YOLO cube model file, e.g. cube_seg_v2.pt")
    ap.add_argument("--quiet", action="store_true", help="Hide detailed internal tool steps")
    a = ap.parse_args(); robot = Robot(view=a.view, slow=a.slow, seed=a.seed, trace=not a.quiet, yolo=a.yolo)
    try:
        if a.task:
            from claude_brain import run_task
            ok, msg = run_task(robot, a.task, a.model); print("Claude verdict:" + ("Success" if ok else "Failure"), msg)
        else: print(stack(robot))
        robot.home(); print(robot.look("stacked"))
    finally: robot.close()

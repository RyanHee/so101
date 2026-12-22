"""Calibrate simulated robot responses using joint recordings from a real-robot LeRobot dataset.

Replay real commands in simulation and tune motor parameters to match recorded joint trajectories.
Use 40 episodes for fitting and 10 held-out episodes for validation. Exclude the gripper because recordings include grasps and the fingers differ from the simulated ones.

    python src/calibrate_servo.py                 # Calibrate and write results to config/servo_real.json
    python src/calibrate_servo.py --check         # Validate the existing config/servo_real.json and plot comparisons
"""
import argparse, glob, json, os
import mujoco, numpy as np
import paths
from mujoco import rollout

NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
DT = 0.005                                                     # Simulation timestep; 1/15 second = 13.33 steps
XML = str(paths.ROBOT / "scene.xml")
# Three values per joint: position gain kp, damping kv, and static friction fric; two shared values: command delay (seconds) and maximum torque
START = {"kp": [100.0] * 5, "kv": [5.0] * 5, "fric": [0.1] * 5, "delay": 0.03, "force": 2.94}


def load(path):
    import pyarrow.parquet as pq
    t = pq.read_table(sorted(glob.glob(path + "/data/*/*.parquet")), columns=["action", "observation.state", "episode_index"])
    A, Q, ep = (np.array(t[c].to_pylist(), float) for c in t.column_names)
    return [(A[ep == k], Q[ep == k]) for k in np.unique(ep)]


def to_rad(x, m):
    """Dataset: first five joints in degrees, gripper in 0-100"""
    lo, hi = m.jnt_range[5]; return np.c_[np.deg2rad(x[:, :5]), lo + (hi - lo) * x[:, 5] / 100]


def make(p=None):
    """Use the model motor parameters when p is None"""
    m = mujoco.MjModel.from_xml_path(XML); m.opt.timestep = DT
    m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT      # Compare only the arm motion
    if p:
        for i in range(5):
            m.actuator_gainprm[i, 0], m.actuator_biasprm[i, 1:3] = p["kp"][i], [-p["kp"][i], -p["kv"][i]]
            m.dof_frictionloss[i] = p["fric"][i]; m.actuator_forcerange[i] = [-p["force"], p["force"]]
    return m


def replay(jobs):
    """jobs: [(parameters, [(commands, actual), ...]), ...]. Simulate in parallel and return simulated joint angles (degrees) for every frame of each recording"""
    ms, x0, U, where = [], [], [], []
    L = max(len(a) for _, eps in jobs for a, _ in eps); T = int(np.ceil(L / 15 / DT)) + 1
    for p, eps in jobs:
        m = make(p); delay = p["delay"] if p else 0.0
        for a, q in eps:
            a, q = to_rad(a, m), to_rad(q, m); i = np.floor((np.arange(T) * DT - delay) * 15 + 1e-6).astype(int)
            u = a[np.clip(i, 0, len(a) - 1)]; u[:, 5] = q[np.clip(i, 0, len(q) - 1), 5]
            ms.append(m); x0.append(np.r_[0, q[0], np.zeros(6)]); U.append(u); where.append(len(a))
    d = [mujoco.MjData(ms[0]) for _ in range(os.cpu_count() or 4)]
    s, _ = rollout.rollout(ms, d, np.array(x0), np.array(U))
    s = np.concatenate([np.array(x0)[:, None], s], 1); out = []
    for k, n in enumerate(where):
        t = np.arange(n) / 15 / DT; j = t.astype(int); w = (t - j)[:, None]; y = s[k, :, 1:6]
        out.append(np.rad2deg(y[j] * (1 - w) + y[np.minimum(j + 1, T)] * w))
    return out


def errors(sim, eps):
    """Exclude folded-arm self-contact frames because collisions are disabled in simulation"""
    return [(s - q[:, :5])[q[:, 1] > -95] for s, (_, q) in zip(sim, eps)]


def pack(p): return np.log(np.r_[p["kp"], p["kv"], p["fric"], p["delay"], p["force"]])
def unpack(x): v = np.exp(x).tolist(); return {"kp": v[:5], "kv": v[5:10], "fric": v[10:15], "delay": v[15], "force": v[16]}


def fit(eps, iters):
    x = pack(START); x0 = x.copy(); lam = 1e-2; h = 0.05; LO, HI = pack({"kp": [3.0] * 5, "kv": [.02] * 5, "fric": [.002] * 5, "delay": .002, "force": 0.5}), pack({"kp": [1500.0] * 5, "kv": [150.0] * 5, "fric": [1.5] * 5, "delay": .2, "force": 6.0})
    def resid(xs):
        sims = replay([(unpack(v), eps) for v in xs]); n = len(eps); out = []
        for i in range(len(xs)):
            e = np.concatenate(errors(sims[i * n:(i + 1) * n], eps)).ravel(); out.append(e / np.sqrt(1 + np.abs(e) / 3))     # Downweight large errors
        return out
    r = resid([x])[0]; cost = lambda r, x: np.mean(r ** 2) + 1e-4 * np.sum((x - x0) ** 2)
    c = cost(r, x); print(f"Initial  {np.sqrt(c):.3f}")
    for it in range(iters):
        J = np.array([(ri - r) / h for ri in resid([x + h * e for e in np.eye(len(x))])]).T
        H = J.T @ J / len(r) + 1e-4 * np.eye(len(x)); g = J.T @ r / len(r) + 1e-4 * (x - x0); old = c
        tries = [np.clip(x - np.clip(np.linalg.solve(H + l * np.diag(np.diag(H)), g), -1, 1), LO, HI) for l in lam * np.array([.01, .1, 1, 10, 100])]
        rs = resid(tries); cs = [cost(a, b) for a, b in zip(rs, tries)]; b = int(np.argmin(cs))
        if cs[b] < c: x, r, c = tries[b], rs[b], cs[b]; lam = np.clip(lam * [.01, .1, 1, 10, 100][b], 1e-6, 1e3)
        else: lam *= 100
        print(f"Iteration {it + 1}  {np.sqrt(c):.3f}", flush=True)
        if b is not None and (old - c) / old < 1e-3 and it > 3: break
    return unpack(x)


def report(p, eps, title):
    print(f"\n{title}\n{'':14}" + "".join(f"{n:>15}" for n in NAMES) + f"{'Mean':>10}")
    for name, v in (("Model defaults", None), ("Calibrated", p)):
        e = np.abs(np.concatenate(errors(replay([(v, eps)]), eps))); print(f"{name:10}" + "".join(f"{x:14.2f}°" for x in e.mean(0)) + f"{e.mean():10.2f}°   (95% of frames below {np.percentile(e, 95):.1f} degrees)")


def plot(p, ep, path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    a, q = ep; s0, s1 = replay([(None, [ep])])[0], replay([(p, [ep])])[0]; t = np.arange(len(a)) / 15
    fig, ax = plt.subplots(5, 1, figsize=(10, 12), sharex=True)
    for i in range(5):
        for y, c, l in ((a, "#bbbbbb", "command"), (q, "#111111", "real"), (s0, "#e07b39", "sim, default"), (s1, "#2a78d6", "sim, calibrated")): ax[i].plot(t, y[:, i], color=c, lw=1.6, label=l)
        ax[i].set_ylabel(NAMES[i] + " (deg)"); ax[i].spines[["top", "right"]].set_visible(False)
    ax[0].legend(ncol=4, frameon=False, loc="lower left", bbox_to_anchor=(0, 1)); ax[-1].set_xlabel("time (s)"); fig.tight_layout(); fig.savefig(path, dpi=110); print("Comparison plot:", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default=None, help="LeRobot dataset directory; defaults to the one under data/real2sim/"); ap.add_argument("--out", default=str(paths.CONFIG / "servo_real.json"))
    ap.add_argument("--check", action="store_true"); ap.add_argument("--iters", type=int, default=15); o = ap.parse_args()
    eps = load(str(o.data or paths.recording()).rstrip("/\\")); test = eps[4::5]; train = [e for i, e in enumerate(eps) if i % 5 != 4]
    if o.check: p = json.load(open(o.out, encoding="utf-8"))
    else: p = fit(train, o.iters); json.dump(p, open(o.out, "w", encoding="utf-8"), indent=1)
    print("\nParameters:", {k: np.round(v, 3).tolist() for k, v in p.items()})
    report(p, train, f"{len(train)} fitting episodes"); report(p, test, f"{len(test)} held-out episodes"); plot(p, test[0], paths.out("servo_fit.png"))

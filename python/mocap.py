"""Turns CMU motion-capture walks into the walker's reference gaits, src/mocap_walk.rs.

    python3 python/mocap.py 07.asf 07_04.amc 07_01.amc 07_12.amc > src/mocap_walk.rs
    python3 python/mocap.py --step-up 83.asf 83_27.amc 83_28.amc 83_29.amc > src/mocap_step_up.rs

The files come from the CMU Graphics Lab Motion Capture Database
(http://mocap.cs.cmu.edu/subjects/07/), which may be copied, modified or
redistributed without permission. Subject 07 walked slowly (trial 4), normally (trial 1)
and briskly (trial 12): one person at three speeds, which the walker blends between.
Subject 83 walked up a few stairs (trials 27-29): the step up, for kerbs.

The walker moves in a plane, so the capture is reduced to the sagittal plane:
forward kinematics gives every joint's 3D position, each limb is projected onto
the plane of the walking direction and vertical, and its angle there becomes the
walker's joint angle. One gait cycle (right heel strike to the next) is cut out,
and its two halves, right-leg stance then left-leg stance, are averaged into one
step, so each table describes "the stance leg" and "the swing leg".
"""

import sys

import numpy as np

SAMPLES = 50  # per step


def rot(axis, deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    i = "xyz".index(axis)
    m = np.eye(3)
    j, k = (i + 1) % 3, (i + 2) % 3
    m[j, j], m[j, k], m[k, j], m[k, k] = c, -s, s, c
    return m


def euler(x, y, z):
    """ASF "axis ... XYZ": rotate about x, then y, then z (applied to column vectors)."""
    return rot("z", z) @ rot("y", y) @ rot("x", x)


def read_asf(path):
    bones, children, section, bone = {}, {}, None, None
    for line in open(path):
        words = line.split()
        if not words or words[0].startswith("#"):
            continue
        if words[0].startswith(":"):
            section = words[0]
            continue
        if section == ":bonedata":
            if words[0] == "begin":
                bone = {"dof": []}
            elif words[0] == "end":
                bones[bone["name"]] = bone
            elif words[0] == "name":
                bone["name"] = words[1]
            elif words[0] == "direction":
                bone["direction"] = np.array([float(w) for w in words[1:4]])
            elif words[0] == "length":
                bone["length"] = float(words[1])
            elif words[0] == "axis":
                bone["axis"] = euler(*[float(w) for w in words[1:4]])
            elif words[0] == "dof":
                bone["dof"] = words[1:]
        elif section == ":hierarchy" and words[0] not in ("begin", "end"):
            children[words[0]] = words[1:]
    return bones, children


def read_amc(path):
    frames, frame = [], None
    for line in open(path):
        words = line.split()
        if not words or words[0].startswith(("#", ":")):
            continue
        if words[0].isdigit() and len(words) == 1:
            frame = {}
            frames.append(frame)
        else:
            frame[words[0]] = [float(w) for w in words[1:]]
    return frames


def positions(bones, children, frame):
    """World position of the far end of every bone, plus the root."""
    out = {}
    root = frame["root"]
    out["root"] = np.array(root[:3])
    stack = [(c, euler(*root[3:6]), out["root"]) for c in children["root"]]
    while stack:
        name, parent, start = stack.pop()
        b = bones[name]
        motion = np.eye(3)
        for dof, value in zip(b["dof"], frame.get(name, [])):
            motion = motion @ rot(dof[1], value)  # dof order, as in the ASF/AMC spec
        world = parent @ b["axis"] @ motion @ b["axis"].T
        end = start + world @ b["direction"] * b["length"]
        out[name] = end
        stack += [(c, world, end) for c in children.get(name, [])]
    return out


def angles(p, s, plane, foot_rest):
    """Side "l" or "r" of pose `p`, in the walker's conventions in `plane` (a function giving a
    vector's forward and up parts): torso pitch (positive leaning back), thigh from straight
    down in the world (positive forward), knee, ankle, upper arm from straight down in the
    world, elbow."""

    def hanging(a, b):  # angle of limb a->b from straight down, positive forward
        x, y = plane(b - a)
        return np.arctan2(x, -y)

    def lying(a, b):  # angle of a->b above forward-horizontal
        x, y = plane(b - a)
        return np.arctan2(y, x)

    x, y = plane(p["thorax"] - p["root"])
    torso = -np.arctan2(x, y)
    thigh = hanging(p[s + "hipjoint"], p[s + "femur"])
    shin = hanging(p[s + "femur"], p[s + "tibia"])
    foot = lying(p[s + "tibia"], p[s + "foot"]) - foot_rest
    upper = hanging(p[s + "clavicle"], p[s + "humerus"])
    fore = hanging(p[s + "humerus"], p[s + "radius"])
    return torso, thigh, shin - thigh, foot - shin, upper, fore - upper


def rest_foot(bones, children, plane):
    """The foot's rest direction (ankle to toe) with the shin vertical: the walker's ankle 0."""
    rest = positions(bones, children, {"root": [0.0] * 6})
    x, y = plane(rest["lfoot"] - rest["ltibia"])
    return np.arctan2(y, x)


def prepare(bones, children, amc):
    """The capture in `amc` as the walker sees it: frames, the walking direction, each side's
    angles per frame (`angles`), and a function giving one side's heel strikes."""
    frames = [positions(bones, children, f) for f in read_amc(amc)]
    # Walking direction from the root's travel; capture is y-up.
    travel = frames[-1]["root"] - frames[0]["root"]
    fwd = np.array([travel[0], 0.0, travel[2]])
    fwd /= np.linalg.norm(fwd)
    up = np.array([0.0, 1.0, 0.0])
    plane = lambda v: (v @ fwd, v @ up)  # noqa: E731

    foot_rest = rest_foot(bones, children, plane)
    left = np.array([angles(p, "l", plane, foot_rest) for p in frames])
    right = np.array([angles(p, "r", plane, foot_rest) for p in frames])

    # Heel strikes: where each ankle, swinging forward, comes almost to a stop (a fifth of its
    # fastest), which holds even where the capture's floor is not quite level.
    def strikes(s):
        x = np.array([p[s + "tibia"] @ fwd for p in frames])
        v = np.gradient(x)
        slow = 0.2 * v.max()
        hits = []
        for i in range(1, len(v)):
            if v[i] < slow <= v[i - 1] and (not hits or i - hits[-1] > 30):  # one per step
                hits.append(i)
        return hits

    return frames, travel, left, right, strikes


def resample(series, a, b):
    t = np.linspace(a, b, SAMPLES, endpoint=False)
    return np.array([np.interp(t, np.arange(len(series)), series[:, k])
                     for k in range(series.shape[1])]).T


def row(torso, stance, swing):
    """One sample of a step table: torso, stance leg and swing leg, then the arms."""
    return [torso, *stance[1:4], *swing[1:4], *stance[4:6], *swing[4:6]]


def clip(bones, children, amc):
    """One averaged step of the walk in `amc`: (speed m/s, step seconds, rows of 11 angles)."""
    frames, travel, left, right, strikes = prepare(bones, children, amc)

    # One stride, right heel strike to the next (at least half a second apart), and the left
    # heel strike nearest its middle.
    r_hits, l_hits = strikes("r"), strikes("l")
    r0 = r_hits[0]
    r1 = next(i for i in r_hits if i - r0 > 60)
    l0 = min((i for i in l_hits if r0 < i < r1), key=lambda i: abs(i - (r0 + r1) / 2))
    print(f"// {amc}: right strikes {r_hits}, left {l_hits}; using {r0}..{l0}..{r1}", file=sys.stderr)

    # Step 1: right foot is stance, left swings; step 2: the other way round.
    stance = (resample(right, r0, l0) + resample(left, l0, r1)) / 2
    swing = (resample(left, r0, l0) + resample(right, l0, r1)) / 2
    step_seconds = (r1 - r0) / 2 / 120.0  # captured at 120 Hz
    scale = 0.0254 / 0.45  # ASF length units to metres
    speed = np.linalg.norm(travel) * scale / ((len(frames) - 1) / 120.0)
    torso = (stance[:, 0] + swing[:, 0]) / 2
    # Keep only the swing of the torso and upper arms about their means: the walker holds its
    # own lean and lets its arms hang, as captured arms carried forward look like reaching.
    torso -= torso.mean()
    arms = (stance[:, 4].mean() + swing[:, 4].mean()) / 2
    stance[:, 4] -= arms
    swing[:, 4] -= arms
    rows = [row(torso[k], stance[k], swing[k]) for k in range(SAMPLES)]
    return speed, step_seconds, rows


def step_up(bones, children, amc):
    """The first step in `amc` whose swing foot lands a level up (at least 10 cm higher than
    it left): (rise m, step seconds, rows of 11 angles), as `clip`'s, torso and arms about
    the step's own means."""
    frames, _, left, right, strikes = prepare(bones, children, amc)
    scale = 0.0254 / 0.45
    hits = sorted([(i, "l") for i in strikes("l")] + [(i, "r") for i in strikes("r")])
    for (i, stance), (j, swing) in zip(hits, hits[1:]):
        if stance == swing:
            continue
        rise = (frames[j][swing + "tibia"][1] - frames[i][swing + "tibia"][1]) * scale
        if rise > 0.10:
            break
    else:
        raise ValueError(f"{amc}: no step up")
    print(f"// {amc}: step up {rise:.3f} m, frames {i}..{j} ({stance} stance)", file=sys.stderr)
    side = {"l": left, "r": right}
    a, b = resample(side[stance], i, j), resample(side[swing], i, j)
    torso = (a[:, 0] + b[:, 0]) / 2
    torso -= torso.mean()
    arms = (a[:, 4].mean() + b[:, 4].mean()) / 2
    a[:, 4] -= arms
    b[:, 4] -= arms
    return rise, (j - i) / 120.0, [row(torso[k], a[k], b[k]) for k in range(SAMPLES)]


def main_step_up():
    """`--step-up subject.asf trial.amc ...`: src/mocap_step_up.rs, the first step up of each
    trial, averaged."""
    bones, children = read_asf(sys.argv[2])
    steps = [step_up(bones, children, amc) for amc in sys.argv[3:]]
    rise = np.mean([s[0] for s in steps])
    seconds = np.mean([s[1] for s in steps])
    rows = np.mean([s[2] for s in steps], axis=0)
    names = " ".join(a.rsplit("/", 1)[-1].removesuffix(".amc") for a in sys.argv[3:])
    print("//! A step up a stair from motion capture, written by python/mocap.py. Do not edit.")
    print(f"//! CMU Graphics Lab Motion Capture Database, trials {names}: one person walking up")
    print("//! stairs. The first step that lands a level up in each, averaged: from the stance foot's")
    print(f"//! heel strike to the swing foot's, in {SAMPLES} samples, as `mocap_walk::Clip::step`.")
    print("#![allow(clippy::approx_constant)] // measured angles, some near 1/π or log10(2) by chance")
    print()
    print("/// How high the captured step was (m), and how long the step took (s).")
    print(f"pub const RISE: f64 = {rise:.4f};")
    print(f"pub const STEP_SECONDS: f64 = {seconds:.4f};")
    print()
    print("/// Per sample, as `mocap_walk::Clip::step`.")
    print(f"pub const STEP_UP: [[f64; 11]; {SAMPLES}] = [")
    for r in rows:
        print("    [" + ", ".join(f"{v:.4f}" for v in r) + "],")
    print("];")


def getup3d(bones, children, amc):
    """A get-up in `amc` as the 3D walker's joint angles (`walker3d`), at 60 Hz: per frame
    its 22 q's (root slides x, y, z; root yaw, roll, pitch; each leg's hip roll, twist and
    pitch, knee, ankle pitch and roll, right leg first; each arm's shoulder and elbow, right
    first), and how far the fitted thigh and shin are from the captured ones (rad)."""
    raw = read_amc(amc)[::2]
    frames = [positions(bones, children, f) for f in raw]
    scale_in = 0.0254 / 0.45

    def unit(v):
        return v / np.linalg.norm(v)

    def rx(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

    def ry(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

    def rz(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    down = np.array([0.0, -1.0, 0.0])
    rest = positions(bones, children, {"root": [0.0] * 6})
    rest_foot = unit(rest["lfoot"] - rest["ltibia"])
    foot_rest = np.arctan2(rest_foot[1], np.hypot(rest_foot[0], rest_foot[2]))
    # Floor and standing hip height from the end, standing.
    def low(p):
        return min(p[b][1] for b in ("lfoot", "rfoot", "ltoes", "rtoes"))
    floor = np.median([low(p) for p in frames[-30:]])
    # Scaled leg for leg (hip to ankle: the walker's 0.86 m); the captures end crouched, so
    # their last hip height is no measure.
    scale = 0.86 / ((bones["lfemur"]["length"] + bones["ltibia"]["length"]) * scale_in)
    start = (frames[0]["lhipjoint"] + frames[0]["rhipjoint"]) / 2

    def leg_dirs(x):
        hip = rx(x[0]) @ ry(x[1]) @ rz(x[2])
        return hip @ down, hip @ rz(x[3]) @ down

    rows, errors = [], []
    legs = {"r": np.array([0.0, 0.0, 0.0, -0.1]), "l": np.array([0.0, 0.0, 0.0, -0.1])}
    # The torso is the pelvis, turned by the capture's root rotation from the neutral pose (a
    # person standing straight): the legs hang from it. (The hips-to-thorax line leans and
    # bends with the spine, and read as a 30-40 degree lean standing.)
    across = rest["rhipjoint"] - rest["lhipjoint"]
    across = unit(across - across[1] * np.array([0.0, 1.0, 0.0]))
    upright = np.column_stack([np.cross([0.0, 1.0, 0.0], across), [0.0, 1.0, 0.0], across])
    for p, f in zip(frames, raw):
        mid = (p["lhipjoint"] + p["rhipjoint"]) / 2
        torso = euler(*f["root"][3:6]) @ upright
        roll = np.arcsin(np.clip(-torso[1, 2], -1, 1))
        pitch = np.arctan2(torso[1, 0], torso[1, 1])
        yaw = np.arctan2(torso[0, 2], torso[2, 2])
        q = [*((mid - start) * scale * scale_in)]
        q[1] = (mid[1] - floor) * scale * scale_in
        q += [yaw, roll, pitch]
        for s in ("r", "l"):
            thigh = torso.T @ unit(p[s + "femur"] - p[s + "hipjoint"])
            shin = torso.T @ unit(p[s + "tibia"] - p[s + "femur"])
            x = legs[s]
            for _ in range(12):  # damped Gauss-Newton, the twist held to its last value
                t, h = leg_dirs(x)
                res = np.concatenate([t - thigh, h - shin, [0.05 * (x[1] - legs[s][1])]])
                jac = np.zeros((7, 4))
                for k in range(4):
                    dx = x.copy()
                    dx[k] += 1e-5
                    t2, h2 = leg_dirs(dx)
                    jac[:, k] = (np.concatenate([t2 - thigh, h2 - shin, [0.05 * (dx[1] - legs[s][1])]]) - res) / 1e-5
                x = x - np.linalg.solve(jac.T @ jac + 1e-4 * np.eye(4), jac.T @ res)
                x[0] = np.clip(x[0], -0.5, 0.5)
                x[1] = np.clip(x[1], -0.6, 0.6)
                x[2] = np.clip(x[2], -1.2, 1.8)
                x[3] = np.clip(x[3], -2.4, 0.0)
            legs[s] = x
            t, h = leg_dirs(x)
            errors.append(max(np.arccos(np.clip(t @ thigh, -1, 1)), np.arccos(np.clip(h @ shin, -1, 1))))
            shin_frame = rx(x[0]) @ ry(x[1]) @ rz(x[2]) @ rz(x[3])
            foot = shin_frame.T @ torso.T @ unit(p[s + "foot"] - p[s + "tibia"])
            ankle = np.arctan2(foot[1], np.hypot(foot[0], foot[2])) - foot_rest
            q += [x[0], x[1], x[2], x[3], ankle, 0.0]
        for s in ("r", "l"):
            upper = torso.T @ unit(p[s + "humerus"] - p[s + "clavicle"])
            shoulder = np.arctan2(upper[0], -upper[1])
            fore = rz(shoulder).T @ torso.T @ unit(p[s + "radius"] - p[s + "humerus"])
            q += [shoulder, np.clip(np.arctan2(fore[0], -fore[1]), 0.0, 2.4)]
        rows.append(q)
    # The captures end crouched: on from there to standing straight over 1.5 s.
    last, stand = np.array(rows[-1]), np.zeros(22)
    stand[:4] = [last[0], 0.94, last[2], last[3]]
    for k in range(1, 91):
        t = 0.5 - 0.5 * np.cos(np.pi * k / 90)
        rows.append(list(last + (stand - last) * t))
    return np.array(rows), np.array(errors)


def main_getup3d():
    """`--getup3d subject.asf trial.amc ...`: src/mocap_getup3d.bin, each get-up as the 3D
    walker's joint angles at 60 Hz (raw little-endian f32: the clip count, then for each clip
    its frame count and its frames of 22 values; see `getup3d`)."""
    bones, children = read_asf(sys.argv[2])
    out = [float(len(sys.argv) - 3)]
    for amc in sys.argv[3:]:
        rows, errors = getup3d(bones, children, amc)
        bad = np.mean(errors > np.radians(20))
        print(f"// {amc}: {len(rows)} frames; thigh/shin fit off by median "
              f"{np.degrees(np.median(errors)):.1f} deg, over 20 deg in {100 * bad:.0f}%; "
              f"hips {rows[0][1]:.2f} m up at the start, {rows[-91][1]:.2f} at the capture's end",
              file=sys.stderr)
        out += [float(len(rows))] + list(rows.ravel())
    sys.stdout.buffer.write(np.array(out, dtype="<f4").tobytes())


def main():
    if sys.argv[1] == "--step-up":
        return main_step_up()
    if sys.argv[1] == "--getup3d":
        return main_getup3d()
    bones, children = read_asf(sys.argv[1])
    clips = sorted(clip(bones, children, amc) for amc in sys.argv[2:])
    names = " ".join(a.rsplit("/", 1)[-1].removesuffix(".amc") for a in sys.argv[2:])
    print("//! Reference gaits from motion capture, written by python/mocap.py. Do not edit.")
    print(f"//! CMU Graphics Lab Motion Capture Database, trials {names}: one person walking")
    print(f"//! at {len(clips)} speeds. Each is one step, from the stance foot's heel strike to the swing")
    print(f"//! foot's, in {SAMPLES} samples. Angles in radians, in the walker's joint conventions.")
    print("#![allow(clippy::approx_constant)] // measured angles, some near 1/π or log10(2) by chance")
    print()
    print("/// One captured walk, averaged into a single step.")
    print("pub struct Clip {")
    print("    /// Walking speed (m/s) and how long one step took (s).")
    print("    pub speed: f64,")
    print("    pub step_seconds: f64,")
    print("    /// Per sample: torso pitch about its mean; stance hip (thigh from vertical, in the")
    print("    /// world), knee, ankle; swing hip (world), knee, ankle; stance-side shoulder (upper")
    print("    /// arm from vertical, in the world), elbow; swing-side shoulder, elbow.")
    print(f"    pub step: [[f64; 11]; {SAMPLES}],")
    print("}")
    print()
    print("/// Slowest first.")
    print(f"pub const CLIPS: [Clip; {len(clips)}] = [")
    for speed, seconds, rows in clips:
        print(f"    Clip {{\n        speed: {speed:.4f},\n        step_seconds: {seconds:.4f},\n        step: [")
        for row in rows:
            print("            [" + ", ".join(f"{v:.4f}" for v in row) + "],")
        print("        ],\n    },")
    print("];")


if __name__ == "__main__":
    main()

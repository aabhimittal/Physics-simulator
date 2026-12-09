//! A walking person in three dimensions: the planar walker's body (`robot::walker`) given the
//! joints it lacks to balance sideways and turn. The root can yaw, roll and pitch; each hip
//! swings forward, out to the side and twists; each ankle pitches and rolls. 22 joints.
//!
//! It walks as the planar walker does, by the motion-capture controller (`robot::imitate`)
//! with a learned policy correcting it, run on a planar stand-in that copies this body's
//! forward-plane joints (`drive3d`). Sideways it balances by SIMBICON's rule (Yin, Loken and
//! van de Panne, 2007) turned through a right angle: the swing foot lands further out the
//! further and faster the body is moving that way, and the stance hip holds the torso level
//! and facing forward. The policy (`env::Task::Walk3d`), trained in 3D, corrects both.

use crate::Vec3;
use crate::robot::{JointKind, Link, Robot};

/// Root joints: the torso's yaw and roll (massless links), then the torso, whose hinge is its
/// pitch.
pub const YAW: usize = 3;
pub const ROLL: usize = 4;
pub const TORSO: usize = 5;
/// Each leg's first joint (hip, sideways), left then right. After it come the hip's twist,
/// the thigh (hip forward and back), the shin (knee), the ankle's pitch, and the foot (ankle
/// roll).
pub const LEGS: [usize; 2] = [6, 12];
/// What each link is, for drawing it as a person (`robot::Part`).
pub const PARTS: [crate::robot::Part; 22] = {
    use crate::robot::Part::*;
    [
        Hidden, Hidden, Hidden, Hidden, Hidden, Torso, Hidden, Hidden, Thigh, Shin, Hidden, Foot,
        Hidden, Hidden, Thigh, Shin, Hidden, Foot, UpperArm, Forearm, UpperArm, Forearm,
    ]
};
const ARMS: [usize; 2] = [18, 20];
/// Offsets from a leg's first joint.
const TWIST: usize = 1;
const THIGH: usize = 2;
const KNEE: usize = 3;
const ANKLE: usize = 4;
const FOOT: usize = 5;

/// The 3D walker under its trained policy, starting mid-stride at walking speed, facing +x.
pub fn walker3d() -> Robot {
    let mut r = walker3d_in_stride(crate::robot::WALKING_SPEED, 0.5);
    r.controller = Some(mimic3d);
    r
}

/// The 3D walker's body: links and motors, at rest at the origin, no controller.
fn body() -> Robot {
    let free = |parent: Option<usize>, kind, axis| {
        Link::new(parent, kind, axis, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, 0.0)
    };
    let mut links = vec![
        free(None, JointKind::Slide, Vec3::X),
        free(Some(0), JointKind::Slide, Vec3::Y),
        free(Some(1), JointKind::Slide, Vec3::Z),
        free(Some(2), JointKind::Hinge, Vec3::Y),
        free(Some(3), JointKind::Hinge, Vec3::X),
        Link::new(
            Some(ROLL),
            JointKind::Hinge,
            Vec3::Z,
            Vec3::ZERO,
            Vec3::Y * 0.32,
            Vec3::new(0.1, 0.32, 0.15),
            40.0,
        ),
    ];
    let motor = |mut l: Link, strength: f64, range: Option<(f64, f64)>| {
        (l.gear, l.free_speed, l.range) = (strength, 12.0, range);
        l
    };
    for side in [1.0, -1.0] {
        let hip = links.len();
        let joint = |parent, axis, pos| {
            Link::new(
                Some(parent),
                JointKind::Hinge,
                axis,
                pos,
                Vec3::ZERO,
                Vec3::ZERO,
                0.0,
            )
        };
        links.push(motor(
            joint(TORSO, Vec3::X, Vec3::Z * (0.1 * side)),
            300.0,
            Some((-0.5, 0.5)),
        ));
        links.push(motor(
            joint(hip, Vec3::Y, Vec3::ZERO),
            150.0,
            Some((-0.6, 0.6)),
        ));
        let segment = |parent, pos, com, half, mass| {
            Link::new(
                Some(parent),
                JointKind::Hinge,
                Vec3::Z,
                pos,
                com,
                half,
                mass,
            )
        };
        links.push(motor(
            segment(
                hip + TWIST,
                Vec3::ZERO,
                Vec3::Y * -0.22,
                Vec3::new(0.06, 0.22, 0.06),
                7.0,
            ),
            300.0,
            Some((-1.2, 1.8)),
        ));
        links.push(motor(
            segment(
                hip + THIGH,
                Vec3::Y * -0.44,
                Vec3::Y * -0.21,
                Vec3::new(0.045, 0.21, 0.045),
                3.3,
            ),
            300.0,
            Some((-2.4, 0.0)),
        ));
        links.push(motor(
            joint(hip + KNEE, Vec3::Z, Vec3::Y * -0.42),
            200.0,
            Some((-1.2, 2.2)),
        ));
        // The foot's roll and the ankle limited, as a foot is: without, a foot pushed on while
        // on its toe or edge rolled over, and the body stood on its top.
        links.push(motor(
            Link::new(
                Some(hip + ANKLE),
                JointKind::Hinge,
                Vec3::X,
                Vec3::ZERO,
                Vec3::new(0.05, -0.04, 0.0),
                Vec3::new(0.11, 0.035, 0.045),
                1.0,
            ),
            150.0,
            Some((-0.8, 0.8)),
        ));
    }
    for side in [1.0, -1.0] {
        let shoulder = links.len();
        let upper = Link::new(
            Some(TORSO),
            JointKind::Hinge,
            Vec3::Z,
            Vec3::new(0.0, 0.58, 0.2 * side),
            Vec3::Y * -0.14,
            Vec3::new(0.04, 0.14, 0.04),
            2.0,
        );
        let fore = Link::new(
            Some(shoulder),
            JointKind::Hinge,
            Vec3::Z,
            Vec3::Y * -0.28,
            Vec3::Y * -0.17,
            Vec3::new(0.035, 0.17, 0.035),
            1.5,
        );
        links.push(motor(upper, 80.0, None));
        links.push(motor(fore, 50.0, Some((0.0, 2.4))));
    }
    let mut r = Robot::new(links);
    r.ground = true;
    r.q[1] = 0.44 + 0.42 + 0.075 + 0.005;
    r
}

/// Sideways balance: the swing hip's angle out to the side per metre the body is beside the
/// stance foot, and per m/s it moves that way. (Found by grids for the hand-written 3D
/// SIMBICON this walker began with, on shoves survived and drift; the policy corrects it.)
const SIDEWAYS_GAINS: (f64, f64) = (0.5, 0.3);

/// Height of the lowest corner of `foot`'s box above the floor.
fn sole(r: &Robot, frames: &[(Vec3, crate::Quat)], foot: usize) -> f64 {
    let (o, rot) = frames[foot];
    let l = &r.links[foot];
    (0..4)
        .map(|k| {
            let p = o + rot
                * (l.com + l.half * Vec3::new([-1.0, 1.0][k & 1], -1.0, [-1.0, 1.0][k >> 1]));
            p.y - r.floor_height(p.x)
        })
        .fold(f64::INFINITY, f64::min)
}

/// The joints the 3D walker shares with the planar walker, as (3D, planar) indices: the
/// slides, the torso's pitch, each leg's hip, knee and ankle pitch, and the arms.
const SAGITTAL: [(usize, usize); 14] = [
    (0, 0),
    (1, 1),
    (2, 2),
    (TORSO, 3),
    (8, 4),
    (9, 5),
    (10, 6),
    (14, 7),
    (15, 8),
    (16, 9),
    (18, 10),
    (19, 11),
    (20, 12),
    (21, 13),
];

/// How far (rad) the 3D policy may move the swing foot's sideways aim and the heading the
/// stance hip holds, on top of `sideways`.
pub const SIDEWAYS_REACH: f64 = 0.3;

/// The 3D walker under the walking policy for 3D (`env::walk3d_policy`, `env::Task::Walk3d`),
/// asked once a frame as it was trained; knocked down, it goes limp.
pub fn mimic3d(r: &mut Robot) {
    let down = r.q[1] - r.floor_height(r.q[0]) < 0.6 || uprightness(r) < 0.5;
    if down {
        return limp(r);
    }
    let frame_start = ((r.time * 60.0).round() - r.time * 60.0).abs() < 1e-6;
    if frame_start || r.adjust.len() != crate::env::WALK3D_ACTIONS {
        let a = crate::env::walk3d_policy(&walk3d_obs(r));
        r.adjust = crate::env::walk3d_adjust(&a);
    }
    drive3d(r);
}

/// The 3D walker driven by the planar walker's motion-capture controller (`robot::imitate`)
/// and the corrections in `Robot::adjust` (`env::WALK3D_ACTIONS` of them: the planar policy's
/// six, then the swing foot's sideways aim and the heading, in radians). Forward motion,
/// stepping and stopping are worked out on a planar stand-in that copies this body's
/// forward-plane joints; sideways balance, turning and the feet's roll by `sideways`. Asked to
/// walk from standing, it stands on one foot before stepping off (`lift_off`).
pub fn drive3d(r: &mut Robot) {
    if uprightness(r) < 0.5 {
        return limp(r); // knocked over, as in `mimic3d`: else nothing keeps the root clear of its lock
    }
    let mut planar = r
        .shadow
        .take()
        .unwrap_or_else(|| Box::new(crate::robot::walker()));
    for (a, b) in SAGITTAL {
        (planar.q[b], planar.qd[b]) = (r.q[a], r.qd[a]);
    }
    // Its forward and sideways are along and across the heading, not the world's x and z.
    let (f, l) = axes(r.heading);
    let along = |v: &[f64], axis: (f64, f64)| v[0] * axis.0 + v[2] * axis.1;
    (planar.q[0], planar.q[2]) = (along(&r.q, f), along(&r.q, l));
    (planar.qd[0], planar.qd[2]) = (along(&r.qd, f), along(&r.qd, l));
    (planar.time, planar.command) = (r.time, r.command);
    let adjust = r.adjust.clone();
    planar.adjust = adjust.iter().take(6).copied().collect();
    let (was_standing, before) = (r.memory[4] == 1.0, planar.memory);
    crate::robot::imitate(&mut planar);
    let frames = r.frames(&r.q);
    // Asked to walk from standing: onto one foot first (`lift_off`), then step off it. Until
    // then the stand-in is kept standing.
    let mut step_off = None;
    if was_standing && planar.memory[4] == 0.0 {
        let (side, stage) = lift_off(r, &frames);
        match stage {
            Some(lifting) => {
                planar.memory = before;
                step_off = Some((side, lifting));
            }
            None => planar.memory[0] = side as f64,
        }
    }
    let mut torque = vec![0.0; r.q.len()];
    for (a, b) in SAGITTAL.into_iter().skip(4) {
        torque[a] = planar.ctrl[b] * planar.links[b].gear;
    }
    r.memory = planar.memory;
    if r.memory[4] == 1.0 {
        // The stand-in has stopped: stand on both feet, balancing in both directions.
        if !was_standing || r.held.len() != r.q.len() {
            settle(r);
        }
        match step_off {
            Some((side, true)) => balance(r, &frames, side, &mut torque),
            Some((side, false)) => stand(r, &frames, side, &mut torque),
            None => close(r, &frames, &mut torque),
        }
        for (i, t) in torque.iter().enumerate().skip(TORSO + 1) {
            r.ctrl[i] = t / r.links[i].gear;
        }
        r.shadow = Some(planar);
        return;
    }
    let offsets = [adjust.get(6), adjust.get(7)].map(|a| a.copied().unwrap_or(0.0));
    sideways(
        r,
        &frames,
        support(r, &frames, &planar),
        offsets,
        &mut torque,
    );
    swing_arms(r, &mut torque);
    for (i, t) in torque.iter().enumerate().skip(TORSO + 1) {
        r.ctrl[i] = t / r.links[i].gear;
    }
    r.target = planar.target;
    r.shadow = Some(planar);
}

/// The leg bearing the weight: the planar controller's stance leg, unless its foot is still
/// more than a centimetre above the other. (Its steps begin as the swinging foot slows for
/// the ground, a moment before it lands; holding the body's roll and heading against a leg
/// still in the air only twists the leg.)
fn support(r: &Robot, frames: &[(Vec3, crate::Quat)], planar: &Robot) -> usize {
    let side = planar.memory[0] as usize;
    let [a, b] = [side, 1 - side].map(|s| sole(r, frames, LEGS[s] + FOOT));
    if a > b + 0.01 { 1 - side } else { side }
}

/// What the 3D walking policy sees: the planar walking policy's observation of the stand-in
/// (`robot::imitation_obs`), then the torso's roll and heading and their rates, the sideways
/// speed, how far the centre of mass is beside the stance foot, each hip's sideways angle
/// (stance, then swing), and how far it is beside the line it set off on (which its reward
/// asks it to keep to). Rates scaled by 0.1.
pub fn walk3d_obs(r: &Robot) -> Vec<f64> {
    let planar = r
        .shadow
        .as_ref()
        .expect("a 3D walker under drive3d has a stand-in");
    let frames = r.frames(&r.q);
    let side = support(r, &frames, planar);
    let (com, _) = centre_of_mass(r, &frames);
    let (offset, sideways_speed, facing) = off_course(r);
    let (_, l) = axes(r.heading);
    let beside = com - frames[LEGS[side] + FOOT].0;
    let mut obs = crate::robot::imitation_obs(planar);
    obs.extend([
        r.q[ROLL],
        0.1 * r.qd[ROLL],
        facing,
        0.1 * r.qd[YAW],
        sideways_speed,
        beside.x * l.0 + beside.z * l.1,
        r.q[LEGS[side]],
        r.q[LEGS[1 - side]],
        offset,
    ]);
    obs
}

/// Forward and sideways along a heading, as (x, z) directions: where the yaw joint at that
/// angle turns +x and +z.
fn axes(heading: f64) -> ((f64, f64), (f64, f64)) {
    let (s, c) = heading.sin_cos();
    ((c, -s), (s, c))
}

/// Sets the walker's course: walk along `heading`. A new heading starts a new line, through
/// where it is now, so a turn is not counted as straying from the old one.
pub fn steer(r: &mut Robot, heading: f64) {
    if heading != r.heading {
        r.heading = heading;
        r.line = [r.q[0], r.q[2]];
    }
}

/// How the walker is keeping to its course (`steer`): how far it is beside the line (toward
/// +z at heading 0), its speed across it, and how far its torso faces off the heading (rad).
pub fn off_course(r: &Robot) -> (f64, f64, f64) {
    let (_, l) = axes(r.heading);
    let offset = (r.q[0] - r.line[0]) * l.0 + (r.q[2] - r.line[1]) * l.1;
    let speed = r.qd[0] * l.0 + r.qd[2] * l.1;
    let facing = (r.q[YAW] - r.heading + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
        - std::f64::consts::PI;
    (offset, speed, facing)
}

/// The 3D walker started as the planar walker starts in stride (`robot::start_in_stride`):
/// at `pace` m/s, `phase` of the way through a step, under `drive3d` (no policy yet).
pub fn walker3d_in_stride(pace: f64, phase: f64) -> Robot {
    let mut r = body();
    let mut planar = crate::robot::walker();
    planar.command = pace;
    crate::robot::start_in_stride(&mut planar, phase);
    for (a, b) in SAGITTAL {
        (r.q[a], r.qd[a]) = (planar.q[b], planar.qd[b]);
    }
    (r.memory, r.command) = (planar.memory, pace);
    r.shadow = Some(Box::new(planar));
    r.controller = Some(drive3d);
    r
}

/// The 3D walker standing still, upright, feet together, under `drive3d` (no policy yet):
/// its stand-in in standing mode, so it stays put until asked to walk.
pub fn walker3d_standing() -> Robot {
    let mut r = body();
    let mut planar = crate::robot::walker();
    planar.command = 0.0;
    crate::robot::start_in_stride(&mut planar, 0.0);
    planar.memory[4] = 1.0;
    r.memory = planar.memory;
    r.command = 0.0;
    r.shadow = Some(Box::new(planar));
    r.controller = Some(drive3d);
    r
}

/// The pose to stand in, taken as the walker stops: the legs as they are, but each knee
/// straightened and each foot put down flat (as `robot::settle` does for the planar walker).
fn settle(r: &mut Robot) {
    r.held = r.q.clone();
    for leg in LEGS {
        r.held[leg + KNEE] = -0.05;
        r.held[leg + ANKLE] = -(r.q[TORSO] + r.q[leg + THIGH] - 0.05);
    }
}

/// Stepping off from standing, on both feet still: the planar walker's standing turned into
/// 3D. Forward: the ankles lean the body over the middle of the feet (`robot::STAND_LEAN`);
/// feet together, the thighs stand straight and the hips hold the torso upright, feet apart,
/// the legs hold the pose they stopped in. Sideways: the hips share holding the torso level
/// and, turning together (with both feet down the legs and pelvis are a parallelogram), slide
/// the pelvis most of the way over the foot it will stand `on`. (The policy's corrections are
/// left out: no policy has yet learned to stand.)
fn stand(r: &Robot, frames: &[(Vec3, crate::Quat)], on: usize, torque: &mut [f64]) {
    let (q, qd, pitch, roll) = (&r.q, &r.qd, r.q[TORSO], r.q[ROLL]);
    let yaw = off_course(r).2;
    let pd = |angle: f64, rate: f64, want: f64, kp: f64| kp * (want - angle) - 0.1 * kp * rate;
    let (com, com_vel) = centre_of_mass(r, frames);
    let (f, l) = axes(r.heading);
    let along = |v: Vec3| v.x * f.0 + v.z * f.1;
    let across = |v: Vec3| v.x * l.0 + v.z * l.1;
    let ankles = LEGS.map(|leg| frames[leg + FOOT].0);
    let [a, b] = ankles.map(along);
    let middle = (a.min(b) - 0.06 + a.max(b) + 0.16) / 2.0;
    let (gain, damping) = crate::robot::STAND_LEAN;
    let lean = gain * (along(com) - middle) + damping * along(com_vel);
    let apart = (a - b).abs() > 0.15;
    let centre = (ankles[0] + ankles[1]) / 2.0;
    let target = SHIFT * across(ankles[on] - centre);
    let slide = slide(
        r,
        across(com - centre) - target,
        across(com - centre),
        across(com_vel),
    );
    for leg in LEGS {
        // Knees straighten gently: the 3D walker stops with the front knee still well bent,
        // and snapping it straight launched the body up and over.
        torque[leg + THIGH] = pd(q[leg + THIGH], qd[leg + THIGH], r.held[leg + THIGH], 600.0);
        torque[leg + KNEE] = pd(q[leg + KNEE], qd[leg + KNEE], r.held[leg + KNEE], 150.0);
        if !apart {
            torque[leg + THIGH] = pd(
                pitch + q[leg + THIGH],
                qd[TORSO] + qd[leg + THIGH],
                0.0,
                400.0,
            ) - 0.5 * pd(pitch, qd[TORSO], 0.0, 600.0);
            torque[leg + KNEE] = pd(q[leg + KNEE], qd[leg + KNEE], r.held[leg + KNEE], 600.0);
        }
        torque[leg + ANKLE] = pd(
            q[leg + ANKLE],
            qd[leg + ANKLE],
            r.held[leg + ANKLE] + lean,
            400.0,
        );
        torque[leg] = -0.5 * pd(roll, qd[ROLL], 0.0, 600.0) + slide;
        torque[leg + TWIST] = -0.5 * pd(yaw, qd[YAW], 0.0, 300.0);
        torque[leg + FOOT] = pd(q[leg + FOOT], qd[leg + FOOT], -(roll + q[leg]), 150.0);
    }
    for shoulder in ARMS {
        torque[shoulder] = pd(q[shoulder], qd[shoulder], 0.0, 60.0);
        torque[shoulder + 1] = pd(q[shoulder + 1], qd[shoulder + 1], 0.2, 30.0);
    }
}

/// Standing on two feet as one support, as it does once stopped: the floor's push on the body
/// is placed where it drives the capture point (`com + v/ω`, where the body would come to rest
/// over a pivot) back to the middle of the feet, anywhere in the outline of both soles, and
/// shared between the feet to put it there. Each foot's share, a force at a point on its sole,
/// becomes its leg's joint torques through the leg's Jacobian; the hips also hold the torso
/// upright, level and facing ahead, each in proportion to the weight its leg bears, and the
/// hip is held at its target height (where it stopped, or rising: `rise`). (`stand` leans
/// each foot on its own ankle and slides the pelvis with the hips, which cannot hold a body
/// still moving over feet a stride apart: stopping, it fell every time.)
fn share(r: &Robot, frames: &[(Vec3, crate::Quat)], onto: Option<usize>, torque: &mut [f64]) {
    let (q, qd, pitch, roll) = (&r.q, &r.qd, r.q[TORSO], r.q[ROLL]);
    let yaw = off_course(r).2;
    let pd = |angle: f64, rate: f64, want: f64, kp: f64| kp * (want - angle) - 0.1 * kp * rate;
    let mass: f64 = r.links.iter().map(|l| l.mass).sum();
    let (com, com_vel) = centre_of_mass(r, frames);
    // On the floor, along and across the heading.
    let (f, l) = axes(r.heading);
    let flat = |v: Vec3| (v.x * f.0 + v.z * f.1, v.x * l.0 + v.z * l.1);
    let world = |(a, c): (f64, f64)| Vec3::new(a * f.0 + c * l.0, 0.0, a * f.1 + c * l.1);
    let soles = LEGS.map(|leg| flat(frames[leg + FOOT].0 + frames[leg + FOOT].1 * Vec3::X * 0.05));
    let floor = r.floor_height(com.x);
    let omega2 = 9.81 / (com.y - floor).max(0.3);
    let (c, v) = (flat(com), flat(com_vel));
    let capture = (c.0 + v.0 / omega2.sqrt(), c.1 + v.1 / omega2.sqrt());
    let middle = match onto {
        // Onto foot `k`: along the line from the other sole to its sole (the only way the
        // body stays over the two soles' outline), a little ahead of the capture point.
        Some(k) => {
            let (a, b) = (soles[1 - k], soles[k]);
            let d = (b.0 - a.0, b.1 - a.1);
            let len = d.0.hypot(d.1).max(1e-6);
            let s = (((capture.0 - a.0) * d.0 + (capture.1 - a.1) * d.1) / len + 0.05) / len;
            let s = s.clamp(0.0, 1.0);
            (a.0 + s * d.0, a.1 + s * d.1)
        }
        None => (
            (soles[0].0 + soles[1].0) / 2.0,
            (soles[0].1 + soles[1].1) / 2.0,
        ),
    };
    // Pushing from beyond the capture point moves it away from that point, at ω times the
    // gap: half its distance from the middle.
    let want = (
        capture.0 + 0.5 * (capture.0 - middle.0),
        capture.1 + 0.5 * (capture.1 - middle.1),
    );
    // Both soles' outline is one sole (±11 cm along, ±4.5 cm across) swept along the line
    // between their middles: the share `w` on foot 0 whose point on that line leaves `want`
    // nearest inside a sole about it, and the point there, `local`, the same in each sole.
    let (mut best, mut w, mut local) = ((f64::INFINITY, 0.0), 0.5, (0.0, 0.0));
    for k in 0..=20 {
        let s = k as f64 / 20.0;
        let on = (
            s * soles[0].0 + (1.0 - s) * soles[1].0,
            s * soles[0].1 + (1.0 - s) * soles[1].1,
        );
        let off = (
            (want.0 - on.0).clamp(-0.11, 0.11),
            (want.1 - on.1).clamp(-0.045, 0.045),
        );
        // Ties (inside several) go to the share nearest even.
        let miss = (
            (want.0 - on.0 - off.0).hypot(want.1 - on.1 - off.1),
            (s - 0.5).abs(),
        );
        if miss < best {
            (best, w, local) = (miss, s, off);
        }
    }
    let at = (
        w * soles[0].0 + (1.0 - w) * soles[1].0 + local.0,
        w * soles[0].1 + (1.0 - w) * soles[1].1 + local.1,
    );
    // The pendulum's push from there, and enough up to hold the hip's height.
    let push = world(((c.0 - at.0) * omega2, (c.1 - at.1) * omega2)) * mass
        + Vec3::Y * mass * (9.81 + 40.0 * (r.held[1] - q[1]) - 12.0 * qd[1]);
    for (k, leg) in LEGS.into_iter().enumerate() {
        let share = [w, 1.0 - w][k];
        let point = world((soles[k].0 + local.0, soles[k].1 + local.1)) + Vec3::Y * floor;
        for j in leg..=leg + FOOT {
            let (o, rot) = frames[j];
            let axis = rot * r.links[j].axis;
            torque[j] = -axis.dot((point - o).cross(push * share)) - 2.0 * qd[j];
        }
        // The push holds only while the sole is down flat: asked more of the ankle than the
        // foot can bear, it tips onto an edge and, the push kept up, rolls on over. Tipped,
        // it is turned back flat instead.
        let up = frames[leg + FOOT].1 * Vec3::Y;
        let tipped = ((up.y.clamp(-1.0, 1.0).acos() - 0.25) / 0.15).clamp(0.0, 1.0);
        for j in [leg + ANKLE, leg + FOOT] {
            let axis = frames[j].1 * r.links[j].axis;
            let flat = 300.0 * axis.dot(up.cross(Vec3::Y)) - 30.0 * qd[j];
            torque[j] = (1.0 - tipped) * torque[j] + tipped * flat;
        }
        torque[leg + THIGH] -= share * pd(pitch, qd[TORSO], 0.0, 600.0);
        torque[leg] -= share * pd(roll, qd[ROLL], 0.0, 600.0);
        torque[leg + TWIST] -= share * pd(yaw, qd[YAW], 0.0, 300.0);
    }
    for shoulder in ARMS {
        torque[shoulder] = pd(q[shoulder], qd[shoulder], 0.0, 60.0);
        torque[shoulder + 1] = pd(q[shoulder + 1], qd[shoulder + 1], 0.2, 30.0);
    }
}

/// How far over the foot it will stand on the pelvis slides the weight with both feet down:
/// any further and the other foot is too lightly loaded for its hip to push on.
const SHIFT: f64 = 0.6;

/// Hip torque (on each hip) that slides the pelvis sideways with both feet down, bringing the
/// centre of mass `off` metres to zero. With both feet down the legs and pelvis are a
/// parallelogram, which gravity tips further the further it `lean`s (m·g per metre, cancelled
/// here with margin); the error is capped, so a distant target is approached at a steady
/// ~0.1 m/s, not lunged at (the walker then cannot stop over a 9 cm-wide foot).
fn slide(r: &Robot, off: f64, lean: f64, speed: f64) -> f64 {
    let weight: f64 = r.links.iter().map(|l| l.mass).sum::<f64>() * 9.81;
    -(1500.0 * off.clamp(-0.015, 0.015) + 300.0 * speed + 0.75 * weight * lean)
}

/// Stepping off from standing, people first put their weight on one foot: lifting a foot
/// still bearing half the weight only kicks the other leg out. Which foot to stand on (the
/// one the centre of mass is nearer, sideways), and whether to wait, sliding the weight over
/// it (`Some(false)`, `stand`) or on it, lifting the other (`Some(true)`, `balance`), or go:
/// that foot is clear of the floor (`None`).
fn lift_off(r: &Robot, frames: &[(Vec3, crate::Quat)]) -> (usize, Option<bool>) {
    let (com, com_vel) = centre_of_mass(r, frames);
    let (_, l) = axes(r.heading);
    let across = |v: Vec3| v.x * l.0 + v.z * l.1;
    let ankles = LEGS.map(|leg| frames[leg + FOOT].0);
    let beside = ankles.map(|ankle| across(com - ankle).abs());
    let side = (beside[1] < beside[0]) as usize;
    let lifted = sole(r, frames, LEGS[1 - side] + FOOT);
    if lifted > 0.03 && beside[side] < 0.04 {
        return (side, None);
    }
    let centre = (ankles[0] + ankles[1]) / 2.0;
    let shifted = (across(com - centre) - SHIFT * across(ankles[side] - centre)).abs() < 0.015
        && across(com_vel).abs() < 0.05;
    (
        side,
        Some(shifted || beside[side] < 0.035 || lifted > 0.005),
    )
}

/// Standing on leg `side`, the weight still sliding over it and then the other foot lifted.
/// The stance leg does it all: forward its ankle leans the body over the foot
/// (`robot::STAND_LEAN`), sideways its ankle's roll puts the centre of pressure where it
/// brings the centre of mass back over the ankle, and its hip holds the torso upright, level
/// and facing ahead. The lifted leg hangs straight down in the world, thigh up, knee bent.
fn balance(r: &Robot, frames: &[(Vec3, crate::Quat)], side: usize, torque: &mut [f64]) {
    let (stance, swing) = (LEGS[side], LEGS[1 - side]);
    let (q, qd, pitch, roll) = (&r.q, &r.qd, r.q[TORSO], r.q[ROLL]);
    let yaw = off_course(r).2;
    let pd = |angle: f64, rate: f64, want: f64, kp: f64| kp * (want - angle) - 0.1 * kp * rate;
    let (com, com_vel) = centre_of_mass(r, frames);
    let (f, l) = axes(r.heading);
    let along = |v: Vec3| v.x * f.0 + v.z * f.1;
    let across = |v: Vec3| v.x * l.0 + v.z * l.1;
    let ankle = frames[stance + FOOT].0;
    let (x, v) = (across(com - ankle), across(com_vel));
    let (gain, damping) = crate::robot::STAND_LEAN;
    let lean = gain * (along(com - ankle) - 0.05) + damping * along(com_vel);
    // Lift once over the foot and nearly still, and having begun, carry on.
    let lift = if (x.abs() < 0.015 && v.abs() < 0.1) || q[swing + KNEE] < -0.15 {
        1.0
    } else {
        0.0
    };
    torque[stance + THIGH] = pd(
        pitch + q[stance + THIGH],
        qd[TORSO] + qd[stance + THIGH],
        0.0,
        400.0,
    ) - pd(pitch, qd[TORSO], 0.0, 600.0);
    torque[stance + KNEE] = pd(q[stance + KNEE], qd[stance + KNEE], -0.05, 600.0);
    torque[stance + ANKLE] = pd(
        q[stance + ANKLE],
        qd[stance + ANKLE],
        -(pitch + q[stance + THIGH] + q[stance + KNEE]) + lean,
        400.0,
    );
    torque[swing + THIGH] = pd(
        pitch + q[swing + THIGH],
        qd[TORSO] + qd[swing + THIGH],
        0.5 * lift,
        200.0,
    );
    torque[swing + KNEE] = pd(q[swing + KNEE], qd[swing + KNEE], -lift, 150.0);
    torque[swing + ANKLE] = pd(
        q[swing + ANKLE],
        qd[swing + ANKLE],
        -(pitch + q[swing + THIGH] + q[swing + KNEE]),
        50.0,
    );
    if lift == 0.0 && sole(r, frames, swing + FOOT) < 0.02 {
        // Both feet still down: both hips slide the weight on over the stance foot.
        let centre = (ankle + frames[swing + FOOT].0) / 2.0;
        let slide = slide(r, x, across(com - centre), v);
        torque[swing] = slide;
        torque[stance] = -pd(roll, qd[ROLL], 0.0, 600.0) + slide;
    } else {
        // Lifting: the leg's hip only holds it hanging (pushing on a leg that is coming off
        // the floor swings it in under the body).
        let hang = pd(roll + q[swing], qd[ROLL] + qd[swing], 0.0, 300.0);
        torque[swing] = hang;
        torque[stance] = -pd(roll, qd[ROLL], 0.0, 600.0) - hang;
    }
    let turn = pd(
        yaw + q[swing + TWIST],
        qd[YAW] + qd[swing + TWIST],
        0.0,
        100.0,
    );
    torque[swing + TWIST] = turn;
    torque[stance + TWIST] = -pd(yaw, qd[YAW], 0.0, 300.0) - turn;
    // On one foot, ankle torque over body weight is how far the centre of pressure is from
    // the ankle: put it beyond the centre of mass (by half its offset, plus 0.3 s of its
    // speed) to push it back, but never past the foot's edge (4.5 cm), or the foot tips onto
    // that edge and skates. A stiff joint target here asked far more than that.
    let weight: f64 = r.links.iter().map(|l| l.mass).sum::<f64>() * 9.81;
    torque[stance + FOOT] = (weight * (1.5 * x + 0.3 * v)).clamp(-0.035 * weight, 0.035 * weight);
    torque[swing + FOOT] = pd(q[swing + FOOT], qd[swing + FOOT], -(roll + q[swing]), 30.0);
    for shoulder in ARMS {
        torque[shoulder] = pd(q[shoulder], qd[shoulder], 0.0, 60.0);
        torque[shoulder + 1] = pd(q[shoulder + 1], qd[shoulder + 1], 0.2, 30.0);
    }
}

/// Stopped with the feet a stride apart: a closing step. Braking onto the front foot (`share`,
/// driving the capture point along the line between the soles to it, while the hips slide the
/// pelvis toward it: the share's own push, the feet and legs a closed loop, barely moved the
/// weight sideways), then, once the forward motion is braked, standing on it (`balance`) while
/// the rear foot is lifted, carried up beside it and put down, the knee straightening as the gap
/// closes. Feet side by side, `share`. Waiting to be over the front foot sideways first did
/// worse: the rear foot, lifted, lands where the body drifts, as in walking.
fn close(r: &Robot, frames: &[(Vec3, crate::Quat)], torque: &mut [f64]) {
    let (f, l) = axes(r.heading);
    let along = |v: Vec3| v.x * f.0 + v.z * f.1;
    let across = |v: Vec3| v.x * l.0 + v.z * l.1;
    let pd = |angle: f64, rate: f64, want: f64, kp: f64| kp * (want - angle) - 0.1 * kp * rate;
    let ankles = LEGS.map(|leg| frames[leg + FOOT].0);
    let front = (along(ankles[1]) > along(ankles[0])) as usize;
    let swing = LEGS[1 - front];
    let gap = along(ankles[front] - ankles[1 - front]);
    let lifted = sole(r, frames, swing + FOOT);
    if gap < 0.06 && lifted < 0.01 {
        return share(r, frames, None, torque);
    }
    let (com, com_vel) = centre_of_mass(r, frames);
    let off = com - ankles[front];
    let braked = (-0.03..0.1).contains(&along(off))
        && along(com_vel).abs() < 0.1
        && across(off).abs() < 0.08
        && across(com_vel).abs() < 0.15;
    if !braked && lifted < 0.01 {
        share(r, frames, Some(front), torque);
        let centre = (ankles[0] + ankles[1]) / 2.0;
        let slide = slide(r, across(off), across(com - centre), across(com_vel));
        for leg in LEGS {
            torque[leg] = -0.5 * pd(r.q[ROLL], r.qd[ROLL], 0.0, 600.0) + slide;
        }
        return;
    }
    balance(r, frames, front, torque);
    // The swing thigh at the angle that puts the foot beside the stance foot: the leg's reach
    // forward, 0.44 sin θ + 0.42 sin(θ+κ), is one sinusoid R sin(θ+φ).
    let (q, qd, pitch) = (&r.q, &r.qd, r.q[TORSO]);
    let bend = -(gap / 0.1).clamp(0.0, 1.0);
    let (re, im) = (0.44 + 0.42 * bend.cos(), 0.42 * bend.sin());
    let reach = (along(ankles[front] - frames[swing + THIGH].0) / re.hypot(im)).clamp(-0.9, 0.9);
    let thigh = reach.asin() - im.atan2(re);
    torque[swing + THIGH] = pd(
        pitch + q[swing + THIGH],
        qd[TORSO] + qd[swing + THIGH],
        thigh,
        200.0,
    );
    torque[swing + KNEE] = pd(q[swing + KNEE], qd[swing + KNEE], bend, 150.0);
}

/// Centre of mass and its velocity.
fn centre_of_mass(r: &Robot, frames: &[(Vec3, crate::Quat)]) -> (Vec3, Vec3) {
    let total: f64 = r.links.iter().map(|l| l.mass).sum();
    let vel = r.velocities_at(frames);
    let (p, v) = r.links.iter().zip(frames).zip(&vel).fold(
        (Vec3::ZERO, Vec3::ZERO),
        |(p, v), ((l, (o, rot)), (w, vo))| {
            let rc = *rot * l.com;
            (p + (*o + rc) * l.mass, v + (*vo + w.cross(rc)) * l.mass)
        },
    );
    (p / total, v / total)
}

/// Sideways balance, turning and the feet's roll, with leg `side` on the ground: the swing
/// leg lands out the way the body drifts (a positive hip angle swings the leg toward -z), the
/// stance hip holds the torso level and facing along its heading (`steer`), the swing leg
/// points straight, and each foot lies flat across. `offsets` move the swing leg's sideways
/// aim and the heading held.
fn sideways(
    r: &Robot,
    frames: &[(Vec3, crate::Quat)],
    side: usize,
    offsets: [f64; 2],
    torque: &mut [f64],
) {
    let (stance, swing) = (LEGS[side], LEGS[1 - side]);
    let (q, qd) = (&r.q, &r.qd);
    let (roll, yaw) = (q[ROLL], off_course(r).2);
    let pd = |angle: f64, rate: f64, want: f64, kp: f64| kp * (want - angle) - 0.1 * kp * rate;
    let (com, com_vel) = centre_of_mass(r, frames);
    let (_, l) = axes(r.heading);
    let across = |v: Vec3| v.x * l.0 + v.z * l.1;
    let ankle = frames[stance + FOOT].0;
    let drift = SIDEWAYS_GAINS.0 * across(com - ankle) + SIDEWAYS_GAINS.1 * across(com_vel);
    let swing_out = pd(
        roll + q[swing],
        qd[ROLL] + qd[swing],
        offsets[0] - drift,
        300.0,
    );
    torque[swing] = swing_out;
    torque[stance] = -pd(roll, qd[ROLL], 0.0, 600.0) - swing_out;
    let swing_turn = pd(
        yaw + q[swing + TWIST],
        qd[YAW] + qd[swing + TWIST],
        0.0,
        100.0,
    );
    torque[swing + TWIST] = swing_turn;
    torque[stance + TWIST] = -pd(yaw, qd[YAW], offsets[1], 300.0) - swing_turn;
    for leg in [stance, swing] {
        let flat = -(roll + q[leg]);
        let kp = if leg == stance { 150.0 } else { 30.0 };
        torque[leg + FOOT] = pd(q[leg + FOOT], qd[leg + FOOT], flat, kp);
    }
}

/// Arms swing opposite their own side's leg, as people's do, which also cancels some of the
/// legs' twist on the body.
fn swing_arms(r: &Robot, torque: &mut [f64]) {
    let (q, qd, pitch) = (&r.q, &r.qd, r.q[TORSO]);
    let pd = |angle: f64, rate: f64, want: f64, kp: f64| kp * (want - angle) - 0.1 * kp * rate;
    for (shoulder, leg) in ARMS.into_iter().zip(LEGS) {
        let want = -0.6 * (pitch + q[leg + THIGH]);
        torque[shoulder] = pd(q[shoulder], qd[shoulder], want, 60.0);
        torque[shoulder + 1] = pd(
            q[shoulder + 1],
            qd[shoulder + 1],
            0.3 + 0.4 * want.max(0.0),
            30.0,
        );
    }
}

/// Which way round the root's three hinges turn: yaw then roll then pitch (as the walker
/// walks), or yaw then pitch then roll. Any such chain of three locks somewhere, where its
/// middle hinge is at ±90° and the other two line up: the first lying right on its side, the
/// second lying face up or down. No pose is near both, so a body that may lie any way
/// (fallen, getting up) is kept in whichever is far from its lock (`keep_clear_of_lock`).
const CHARTS: [[Vec3; 3]; 2] = [[Vec3::Y, Vec3::X, Vec3::Z], [Vec3::Y, Vec3::Z, Vec3::X]];

/// Re-expresses the root in chart `chart` (`CHARTS`): the same pose and motion, the hinges
/// turned the other way round. The torso's frame, and so every limb, is unchanged.
pub fn set_chart(r: &mut Robot, chart: usize) {
    let frames = r.frames(&r.q);
    let (rot, spin) = (frames[TORSO].1, r.velocities_at(&frames)[TORSO].0);
    let order = [glam::EulerRot::YXZ, glam::EulerRot::YZX][chart];
    let (a, b, c) = rot.to_euler(order);
    for (k, axis) in CHARTS[chart].into_iter().enumerate() {
        r.links[YAW + k].axis = axis;
    }
    r.q[YAW..=TORSO].copy_from_slice(&[a, b, c]);
    // The hinges' rates that give the same spin: their axes, in the world, as columns.
    let frames = r.frames(&r.q);
    let columns: [Vec3; 3] = std::array::from_fn(|k| frames[YAW + k].1 * r.links[YAW + k].axis);
    let rates = glam::DMat3::from_cols(columns[0], columns[1], columns[2]).inverse() * spin;
    r.qd[YAW..=TORSO].copy_from_slice(&rates.to_array());
}

/// The chart the root is in (`CHARTS`).
pub fn chart(r: &Robot) -> usize {
    (r.links[ROLL].axis != Vec3::X) as usize
}

/// Keeps a body that may lie any way clear of its root's lock: switches chart once the
/// middle hinge passes 1.2 rad (the other's middle is then at most 0.37 rad).
pub fn keep_clear_of_lock(r: &mut Robot) {
    if r.q[ROLL].abs() > 1.2 {
        set_chart(r, 1 - chart(r));
    }
}

/// The joints the 3D get-up policy moves (`env::Task::GetUp3d`): every motor, each leg's hip
/// (sideways, twist, forward), knee, ankle and foot roll, then each arm's shoulder and elbow.
pub const GETUP_JOINTS: [usize; 16] = [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21];
/// The range of target angles the policy picks from, per joint, in `GETUP_JOINTS` order.
pub const GETUP_RANGE: [(f64, f64); 16] = {
    const LEG: [(f64, f64); 6] = [
        (-0.5, 0.5),
        (-0.6, 0.6),
        (-1.2, 1.8),
        (-2.4, 0.0),
        (-0.8, 0.8),
        (-0.5, 0.5),
    ];
    const ARM: [(f64, f64); 2] = [(-2.5, 2.5), (0.0, 2.4)];
    [
        LEG[0], LEG[1], LEG[2], LEG[3], LEG[4], LEG[5], LEG[0], LEG[1], LEG[2], LEG[3], LEG[4],
        LEG[5], ARM[0], ARM[1], ARM[0], ARM[1],
    ]
};

/// Getting up: every joint a stiff spring-damper toward the target angle in `Robot::adjust`
/// (in `GETUP_JOINTS` order), which a learned policy sets (`env::Task::GetUp3d`); the root
/// kept clear of its lock.
pub fn get_up(r: &mut Robot) {
    keep_clear_of_lock(r);
    for (k, &joint) in GETUP_JOINTS.iter().enumerate() {
        let want = r.adjust.get(k).copied().unwrap_or(r.q[joint]);
        let kp = if joint >= ARMS[0] { 80.0 } else { 600.0 };
        let torque = kp * (want - r.q[joint]) - 0.1 * kp * r.qd[joint];
        r.ctrl[joint] = torque / r.links[joint].gear;
    }
}

/// What the 3D get-up policy sees: which way is up, in the torso's own frame (lying on its
/// back, front or side alike), the torso's rotation rate in that frame, hip height above the
/// floor, the body's velocity, each joint's angle and rate, and how high each foot is. Rates
/// scaled by 0.1.
pub fn getup_obs(r: &Robot) -> Vec<f64> {
    let frames = r.frames(&r.q);
    let rot = frames[TORSO].1;
    let up = rot.inverse() * Vec3::Y;
    let spin = rot.inverse() * r.velocities_at(&frames)[TORSO].0 * 0.1;
    let mut obs = vec![up.x, up.y, up.z, spin.x, spin.y, spin.z];
    obs.push(r.q[1] - r.floor_height(r.q[0]));
    obs.extend(r.qd[..3].iter().map(|v| 0.1 * v));
    obs.extend(GETUP_JOINTS.iter().map(|&j| r.q[j]));
    obs.extend(GETUP_JOINTS.iter().map(|&j| 0.1 * r.qd[j]));
    obs.extend(LEGS.map(|leg| sole(r, &frames, leg + FOOT)));
    obs
}

/// How upright the torso is: its up direction's height, 1 standing, 0 lying, -1 upside down.
pub fn uprightness(r: &Robot) -> f64 {
    (r.frames(&r.q)[TORSO].1 * Vec3::Y).y
}

/// Puts the 3D walker in a crouch, `depth` from 0 (standing) to 1 (a deep squat), its torso
/// pitched `lean` rad (negative leans forward), both feet flat on the floor beneath it.
pub fn crouch(r: &mut Robot, depth: f64, lean: f64) {
    r.q[TORSO] = lean;
    let (thigh, knee) = (1.4 * depth, -2.2 * depth); // thigh's angle in the world, forward
    for leg in LEGS {
        r.q[leg + THIGH] = thigh - lean;
        r.q[leg + KNEE] = knee;
        r.q[leg + ANKLE] = -(thigh + knee);
    }
    let frames = r.frames(&r.q);
    let low = LEGS
        .map(|leg| sole(r, &frames, leg + FOOT))
        .into_iter()
        .fold(f64::INFINITY, f64::min);
    r.q[1] -= low - 0.001;
}

/// Standing: hips up, torso upright, both feet on the floor.
pub fn is_standing(r: &Robot) -> bool {
    let frames = r.frames(&r.q);
    r.q[1] - r.floor_height(r.q[0]) > 0.85
        && uprightness(r) > 0.95
        && LEGS.iter().all(|&leg| sole(r, &frames, leg + FOOT) < 0.01)
}

/// Poses of the 3D walker lying where a shove left it: 24 falls, shoved every way (eight
/// directions, at random strengths and moments), each left to come to rest. Get-up practice
/// starts here.
pub fn fallen_poses() -> &'static [Vec<f64>] {
    static POSES: std::sync::OnceLock<Vec<Vec<f64>>> = std::sync::OnceLock::new();
    POSES.get_or_init(|| {
        let mut rng = crate::env::Rng::new(3);
        let mut poses = Vec::new();
        for k in 0.. {
            if poses.len() == 24 || k == 96 {
                break;
            }
            let angle = (k % 8) as f64 * std::f64::consts::FRAC_PI_4 + 0.3 * rng.uniform();
            let strength = 750.0 + 250.0 * rng.uniform();
            let at = 90 + (30.0 * (rng.uniform() + 1.0)) as usize;
            let mut r = walker3d();
            for frame in 0..480 {
                if (at..at + 18).contains(&frame) {
                    let torso = r.frames(&r.q)[TORSO];
                    r.external = vec![crate::robot::Push {
                        link: TORSO,
                        at: torso.0 + torso.1 * Vec3::Y * 0.3,
                        force: Vec3::new(angle.cos(), 0.0, angle.sin()) * strength,
                    }];
                } else {
                    r.external.clear();
                }
                if r.q[1] < 0.6 {
                    r.controller = Some(limp);
                }
                r.step(1.0 / 60.0, 16);
            }
            // Stored in the walking chart, as every 3D walker starts in it.
            set_chart(&mut r, 0);
            if r.q[1] < 0.6 && r.q.iter().all(|v| v.is_finite()) {
                poses.push(r.q);
            }
        }
        poses
    })
}

/// No effort anywhere.
fn limp(r: &mut Robot) {
    keep_clear_of_lock(r);
    r.ctrl.iter_mut().for_each(|c| *c = 0.0);
}

/// Human get-ups from motion capture as the 3D walker's joint angles, 60 frames a second
/// (`python/mocap.py --getup3d`: CMU subject 140 getting up from face down, on a side and on
/// the back, two each), each ending standing.
pub fn getup_clips() -> &'static [Vec<[f64; 22]>] {
    static CLIPS: std::sync::OnceLock<Vec<Vec<[f64; 22]>>> = std::sync::OnceLock::new();
    CLIPS.get_or_init(|| {
        let raw: Vec<f64> = include_bytes!("mocap_getup3d.bin")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b) as f64)
            .collect();
        let mut at = 1;
        (0..raw[0] as usize)
            .map(|_| {
                let frames = raw[at] as usize;
                at += 1;
                let clip = raw[at..at + 22 * frames]
                    .chunks(22)
                    .map(|f| std::array::from_fn(|k| f[k]))
                    .collect();
                at += 22 * frames;
                clip
            })
            .collect()
    })
}

/// Frame `k` of a get-up clip, the last once past its end.
pub fn clip_frame(clip: &[[f64; 22]], k: usize) -> [f64; 22] {
    clip[k.min(clip.len() - 1)]
}

/// How far the body's lowest point is above the floor (negative: through it).
pub fn lowest(r: &Robot) -> f64 {
    let frames = r.frames(&r.q);
    let mut low = f64::INFINITY;
    for (l, (o, rot)) in r.links.iter().zip(&frames) {
        if l.mass == 0.0 {
            continue;
        }
        for k in 0..8 {
            let sign = Vec3::new(
                [-1.0, 1.0][k & 1],
                [-1.0, 1.0][(k >> 1) & 1],
                [-1.0, 1.0][k >> 2],
            );
            let p = *o + *rot * (l.com + l.half * sign);
            low = low.min(p.y - r.floor_height(p.x));
        }
    }
    low
}

/// Getting up from lying face down (`crawl`): each keyframe is how long the move to it takes
/// (s), then the torso's pitch, each thigh's angle in the world (forward from hanging down),
/// knee, ankle, shoulder and elbow. Hands under the shoulders; pushed up onto hands and knees;
/// on all fours; sitting back; kneeling upright on the feet tucked flat under level shins.
/// Found by an evolution search over 24 noisy face-down starts, facing four ways (from 8 of 24
/// reaching a still kneel by hand to 24); on 96 starts it had not seen, 95 knelt.
const CRAWL: [(f64, [f64; 6]); 6] = [
    (
        1.0,
        [
            -std::f64::consts::FRAC_PI_2,
            -std::f64::consts::FRAC_PI_2,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
    ),
    (
        1.72,
        [
            -std::f64::consts::FRAC_PI_2,
            -std::f64::consts::FRAC_PI_2,
            0.0,
            0.0,
            1.97,
            1.59,
        ],
    ),
    (1.28, [-1.41, 1.07, -2.25, 0.96, 1.64, -0.11]),
    (1.19, [-1.37, 1.37, -1.46, 1.53, 1.50, -0.18]),
    (1.73, [-0.53, 0.79, -2.84, 1.88, 1.22, 0.0]),
    (
        1.81,
        [
            0.0,
            2.4 - std::f64::consts::FRAC_PI_2,
            -2.4,
            std::f64::consts::FRAC_PI_2,
            0.0,
            0.2,
        ],
    ),
];
/// How long the kneel is held before rising, so the body is still.
const KNEEL_HOLD: f64 = 1.0;

/// Starts getting up from lying down (`roll` onto the front if need be, `crawl`, then `rise`),
/// facing the way it lies.
pub fn begin_get_up(r: &mut Robot) {
    set_chart(r, 0);
    r.adjust = vec![r.time];
    r.held = r.q.clone();
    // Not face down (the chest's forward axis pointing down): roll over first.
    let face = (r.frames(&r.q)[TORSO].1 * Vec3::X).y;
    r.controller = Some(if face > -0.6 { roll } else { crawl });
}

/// Rolling from the back or a side onto the front (`roll`): each keyframe is how long the
/// move to it takes (s), then the right leg's hip sideways, twist, thigh, knee and ankle, the
/// left leg's, and the right and left arms' shoulder and elbow; then it eases flat. Targets
/// past a joint's range press it against its limit. Found as `CRAWL` was, over 16 noisy
/// face-up starts facing four ways (none rolled over by hand, all 16 after 29 generations);
/// of 48 it had not seen, 45 rolled over.
const ROLL_OVER: [(f64, [f64; 14]); 3] = [
    (
        0.82,
        [
            -0.44, -2.15, 3.75, -0.4, -0.17, -1.24, 0.13, 1.71, -0.17, 2.01, -2.14, 0.25, 2.25,
            0.44,
        ],
    ),
    (
        1.07,
        [
            -1.03, 1.23, 1.36, -2.54, 0.57, 0.89, 1.71, 1.08, -2.56, -0.55, -1.75, 0.51, -0.1, 0.31,
        ],
    ),
    (
        0.3,
        [
            0.08, 0.52, 1.06, 0.84, 1.41, -1.88, 1.43, 0.22, 1.49, -0.82, -0.45, -1.61, 0.29, -1.71,
        ],
    ),
];
/// The joints `ROLL_OVER`'s keyframes set, in order.
const ROLL_JOINTS: [usize; 14] = [6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21];
/// How long `roll` takes to ease flat, then how long it lies still before looking again.
const ROLL_FLAT: f64 = 1.45;

/// Rolling over (`ROLL_OVER`): every joint eased from where it started through the keyframes to
/// lying straight, the root's hinges switched clear of their lock as it passes over its side.
/// Then it gets up again (`begin_get_up`): face down, it crawls; if the roll did not take it
/// over, it rolls again.
fn roll(r: &mut Robot) {
    keep_clear_of_lock(r);
    let t = r.time - r.adjust[0];
    let mut keys = vec![(0.0, r.held.clone())];
    for (dt, targets) in ROLL_OVER {
        let mut q = vec![0.0; r.q.len()];
        for (j, v) in ROLL_JOINTS.into_iter().zip(targets) {
            q[j] = v;
        }
        keys.push((keys.last().unwrap().0 + dt, q));
    }
    keys.push((keys.last().unwrap().0 + ROLL_FLAT, vec![0.0; r.q.len()]));
    if t >= keys.last().unwrap().0 + 1.0 {
        return begin_get_up(r);
    }
    let want = ease(&keys, t);
    for (j, want) in want.into_iter().enumerate().skip(TORSO + 1) {
        let kp = if j >= ARMS[0] { 128.95 } else { 602.69 };
        r.ctrl[j] = (kp * (want - r.q[j]) - 0.1 * kp * r.qd[j]) / r.links[j].gear;
    }
}

/// The pose at time `t` along keyframes (time, pose), eased between them, the last held.
fn ease(keys: &[(f64, Vec<f64>)], t: f64) -> Vec<f64> {
    let i = keys.iter().rposition(|(at, _)| *at <= t).unwrap();
    match keys.get(i + 1) {
        Some((next, b)) => {
            let (at, a) = &keys[i];
            let s = 0.5 - 0.5 * (std::f64::consts::PI * (t - at) / (next - at)).cos();
            a.iter().zip(b).map(|(a, b)| a + (b - a) * s).collect()
        }
        None => keys[i].1.clone(),
    }
}

/// Crawling from lying face down to kneeling: every joint eased (as `rise` eases the hips)
/// from where it started through the `CRAWL` keyframes, the hips also holding the torso's
/// pitch and keeping it level, each hip's sideways swing and twist held straight. Each foot's
/// roll is held flat while crawling, then let go as it sits back: kneeling, the feet lie along
/// the shins and the knees and feet close a loop through the floor, and a foot held at an
/// angle fought it, rocking the body until it slid. Kneeling still, it rises (`begin_rise`);
/// not kneeling upright, it starts again.
fn crawl(r: &mut Robot) {
    let t = r.time - r.adjust[0];
    let mut keys = vec![(0.0, r.held.clone())];
    for (dt, [pitch, thigh, knee, ankle, shoulder, elbow]) in CRAWL {
        let mut q = vec![0.0; r.q.len()];
        q[TORSO] = pitch;
        for leg in LEGS {
            q[leg + THIGH] = thigh - pitch;
            q[leg + KNEE] = knee;
            q[leg + ANKLE] = ankle;
        }
        for arm in ARMS {
            q[arm] = shoulder;
            q[arm + 1] = elbow;
        }
        keys.push((keys.last().unwrap().0 + dt, q));
    }
    let (sat, knelt) = (keys[5].0, keys[6].0);
    if t >= knelt + KNEEL_HOLD {
        // Not kneeling upright (it fell back onto its face, or over): start again.
        return if uprightness(r) > 0.9 {
            begin_rise(r)
        } else {
            begin_get_up(r)
        };
    }
    let want = ease(&keys, t);
    let pd = |j: usize, want: f64, kp: f64| kp * (want - r.q[j]) - 0.1 * kp * r.qd[j];
    let flat = 600.0 * ((knelt - t) / (knelt - sat)).clamp(0.0, 1.0);
    let mut torque = vec![0.0; r.q.len()];
    for leg in LEGS {
        torque[leg] = pd(leg, 0.0, 600.0);
        torque[leg + TWIST] = pd(leg + TWIST, 0.0, 600.0);
        for j in [leg + THIGH, leg + KNEE, leg + ANKLE] {
            torque[j] = pd(j, want[j], 441.0);
        }
        torque[leg + FOOT] = pd(leg + FOOT, 0.0, flat);
        torque[leg + THIGH] -= 0.5 * pd(TORSO, want[TORSO], 585.0);
        torque[leg] -= 0.5 * pd(ROLL, 0.0, 600.0);
    }
    for arm in ARMS {
        torque[arm] = pd(arm, want[arm], 404.0);
        torque[arm + 1] = pd(arm + 1, want[arm + 1], 404.0);
    }
    for (i, t) in torque.iter().enumerate().skip(TORSO + 1) {
        r.ctrl[i] = t / r.links[i].gear;
    }
}

/// How long standing up from a crouch or kneeling takes (`rise`), in seconds, and the hip
/// height it rises to (legs straight it would be 0.935 m).
const RISE_TIME: f64 = 2.5;
const RISEN: f64 = 0.9;

/// Starts standing up from a crouch or kneeling, the feet sole-down on the floor (`rise`),
/// facing the way the body faces now.
pub fn begin_rise(r: &mut Robot) {
    set_chart(r, 0);
    r.adjust = vec![r.time, r.q[1], r.q[LEGS[0] + KNEE], r.q[LEGS[1] + KNEE]];
    r.held = r.q.clone();
    steer(r, r.q[YAW]);
    r.controller = Some(rise);
}

/// Standing up from a crouch or kneeling: standing on both feet as one support (`share`), the
/// hip height it holds raised smoothly over `RISE_TIME`. The legs straighten as the hip goes
/// up, the feet staying where they are; the torso comes upright at once. Up, it stands as the
/// walker stands when it stops (`drive3d`).
fn rise(r: &mut Robot) {
    if uprightness(r) < 0.5 {
        r.controller = Some(limp); // knocked over: as `mimic3d` does
        return limp(r);
    }
    let (start, low) = (r.adjust[0], r.adjust[1]);
    let t = ((r.time - start) / RISE_TIME).min(1.0);
    if t == 1.0 {
        let standing = walker3d_standing();
        (r.memory, r.shadow, r.command) = (standing.memory, standing.shadow, 0.0);
        r.adjust.clear();
        settle(r);
        r.held[1] = RISEN; // not where the hip got to: held lower, the stance sags
        r.controller = Some(drive3d);
        return drive3d(r);
    }
    r.held[1] = low + (RISEN - low) * (0.5 - 0.5 * (std::f64::consts::PI * t).cos());
    let frames = r.frames(&r.q);
    let mut torque = vec![0.0; r.q.len()];
    share(r, &frames, None, &mut torque);
    let pd = |a: f64, rate: f64, want: f64, kp: f64| kp * (want - a) - 0.1 * kp * rate;
    // Kneeling with both shins along the floor, no foot is under the body yet, and the share's
    // push, as if on the soles, only straightened the knees, which with the knees on the
    // floor shoves the hips forward onto the face. Instead the knees stay folded and the
    // ankles stand the shins up, the feet's roll left free; the share takes over each leg as
    // its shin rises (fully at 20° up), or once the other shin is steep (37°): a foot is then
    // under the body. On one knee or crouching, a shin is already steep and the share has it
    // all; the feet's roll goes back to it as the steeper shin rises.
    let steep = LEGS
        .map(|leg| -(frames[leg + ANKLE].0 - frames[leg + KNEE].0).normalize().y)
        .into_iter()
        .fold(f64::NEG_INFINITY, f64::max);
    let w = (3.0 * steep).clamp(0.0, 1.0);
    // Each hip's sideways swing and twist held near straight: folded deep, a leg is light and
    // the weight not yet on its foot, and its share's torques there swung it in and rolled the
    // foot onto its side.
    for leg in LEGS {
        for j in [leg, leg + TWIST] {
            torque[j] += -1000.0 * r.q[j] - 100.0 * r.qd[j];
        }
        let fold = r.adjust[2 + (leg == LEGS[1]) as usize];
        let hold = pd(r.q[leg + KNEE], r.qd[leg + KNEE], fold, 600.0);
        let lift = pd(r.q[leg + ANKLE], r.qd[leg + ANKLE], 0.8, 600.0);
        let own = (-3.0 * (frames[leg + ANKLE].0 - frames[leg + KNEE].0).normalize().y)
            .max(5.0 * (steep - 0.4))
            .clamp(0.0, 1.0);
        torque[leg + KNEE] = own * torque[leg + KNEE] + (1.0 - own) * hold;
        torque[leg + ANKLE] = own * torque[leg + ANKLE] + (1.0 - own) * lift;
        torque[leg + FOOT] = w * torque[leg + FOOT] - (1.0 - w) * 10.0 * r.qd[leg + FOOT];
    }
    for (i, t) in torque.iter().enumerate().skip(TORSO + 1) {
        r.ctrl[i] = t / r.links[i].gear;
    }
}

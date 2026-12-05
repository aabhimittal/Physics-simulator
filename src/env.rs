//! Reinforcement-learning environments over the robots: the usual
//! `reset` / `step` / observation / reward contract (as in Gymnasium).
//!
//! An action is one number in [-1, 1] per motor, in joint order.

use crate::Vec3;
use crate::robot::{self, ARM_TIP, Robot};
use crate::walker3d;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Task {
    /// Cart-pole: keep the pole upright and the cart on the rail.
    /// Observation `[cart x, cart speed, pole angle, pole rate]`; reward 1 per step alive.
    Balance,
    /// Hopper: move in +x without falling.
    /// Observation `[height, pitch, hip, leg, then the five joint rates]`;
    /// reward = forward speed + 1 alive - a small penalty on motor effort.
    Hop,
    /// Arm: bring the tip to a random target.
    /// Observation `[four joint angles, four rates, target - tip]`; reward = -distance.
    Reach,
    /// Walker: walk like the motion capture (`robot::imitate`), the policy correcting the
    /// controller's joint targets. Observation `robot::walk_obs` (in stance/swing order, then
    /// the floor ahead); action in stance/swing order; reward = how closely the pose matches
    /// the capture, plus walking at the speed asked for, which changes now and then between
    /// 0.6 and 1.6 m/s; a quarter of episodes start standing still, and half on a random
    /// course of slopes and steps (`course`) up to 15% and 15 cm.
    Imitate,
    /// Walker, fallen: get up. The policy sets a target angle for each joint it moves
    /// (`robot::GETUP_JOINTS`); observation `robot::getup_obs`; reward = hip height times
    /// uprightness, plus a bonus for standing on both feet.
    GetUp,
    /// The 3D walker: walk like the motion capture, as `Imitate`, and keep straight. The
    /// policy corrects the planar controller's targets as `Imitate` does, and the sideways
    /// rule's foot placement and heading (`walker3d::drive3d`), and standing's lean and heading
    /// once stopped; observation `walker3d::walk3d_obs`; reward as `Imitate`'s, plus keeping to
    /// the line it set off on. Shoved forward, back and sideways; asked to turn and to stop.
    Walk3d,
    /// The 3D walker, fallen any way: get up. As `GetUp`, with every 3D joint
    /// (`walker3d::GETUP_JOINTS`), half the time from `walker3d::fallen_poses`, otherwise
    /// crouched (`walker3d::crouch`) or standing but jostled; observation
    /// `walker3d::getup_obs`; reward = hip height times uprightness (doubled when still and
    /// nearly up), plus a bonus for standing.
    GetUp3d,
    /// The 3D walker gets up as a person did (`walker3d::getup_clips`), as DeepMimic: each
    /// episode starts at a random moment of a random get-up, the policy's targets are the
    /// capture's joint angles plus its corrections (up to 0.5 rad), and it is paid for
    /// matching the capture's pose, uprightness and height as it goes on; observation
    /// `walker3d::getup_obs` and the capture 0.1 s ahead (its 16 joint angles, its hip height
    /// and which way up its torso is, in the torso's own frame). Ends if it drops 0.35 m below
    /// the capture.
    GetUp3dMimic,
}

/// Corrections the imitation policy makes: torso lean, swing hip, knee and ankle, stance
/// knee and ankle; each up to `IMITATE_REACH` radians either way.
pub const IMITATE_ACTIONS: usize = 6;
pub const IMITATE_REACH: f64 = 0.3;
/// The paces (m/s) the walking policy is trained for.
pub const WALKING_PACE: (f64, f64) = (robot::SLOWEST_WALK, 1.6);
/// The 3D walking policy's corrections: `Imitate`'s six, then the swing foot's sideways aim
/// and the heading (`walker3d::SIDEWAYS_REACH` radians either way).
pub const WALK3D_ACTIONS: usize = IMITATE_ACTIONS + 2;

/// A 3D walking action, each entry in [-1, 1], as the corrections `walker3d::drive3d` takes.
pub fn walk3d_adjust(action: &[f64]) -> Vec<f64> {
    action
        .iter()
        .enumerate()
        .map(|(k, a)| {
            let reach = if k < IMITATE_ACTIONS {
                IMITATE_REACH
            } else {
                walker3d::SIDEWAYS_REACH
            };
            reach * if a.is_nan() { 0.0 } else { a.clamp(-1.0, 1.0) }
        })
        .collect()
}

/// A random walking course from `from` to 30 m along: runs of 1 to 3 m at slopes up to
/// `slope`, some of them starting with a step of up to `step` m up or down.
pub fn course(rng: &mut Rng, from: f64, slope: f64, step: f64) -> Vec<[f64; 2]> {
    let (mut x, mut y, mut points) = (from, 0.0, vec![[from, 0.0]]);
    while x < 30.0 {
        if rng.uniform() > 0.4 {
            (x, y) = (x + 0.01, y + step * rng.uniform());
            points.push([x, y]);
        }
        let run = 2.0 + rng.uniform();
        (x, y) = (x + run, y + slope * rng.uniform() * run);
        points.push([x, y]);
    }
    points
}

/// Result of one `Env::step`.
pub struct Step {
    pub obs: Vec<f64>,
    pub reward: f64,
    /// The task failed (pole or robot fell); the episode is over.
    pub terminated: bool,
    /// The time limit was reached; the episode is cut off, not failed.
    pub truncated: bool,
}

/// Small deterministic random number generator (xorshift64*), so a seed fixes an episode.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    /// Uniform in [-1, 1).
    pub fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let bits = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11;
        bits as f64 / (1u64 << 52) as f64 - 1.0
    }
}

pub struct Env {
    pub robot: Robot,
    pub task: Task,
    steps: u32,
    /// Random shoves while imitating: the generator, and the shove's steps left.
    rng: Rng,
    shove_left: u32,
    /// The walking speed the imitating walker is asked to change to (m/s).
    pace: f64,
    /// The heading the 3D walker is asked to turn to, and how fast it turns there (rad/s).
    turn: (f64, f64),
    /// The captured get-up being imitated, and the frame its episode started at.
    clip: (usize, usize),
}

impl Env {
    /// Control period: one action is held for this long.
    pub const DT: f64 = 1.0 / 60.0;
    /// Episodes are cut off after this many steps (10 s).
    pub const MAX_STEPS: u32 = 600;

    pub fn new(task: Task) -> Env {
        let mut env = Env {
            robot: Robot::new(Vec::new()),
            task,
            steps: 0,
            rng: Rng::new(0),
            shove_left: 0,
            pace: 0.0,
            turn: (0.0, 0.0),
            clip: (0, 0),
        };
        env.reset(0);
        env
    }

    /// Joints that have a motor, in order. The action has one entry for each.
    fn motors(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.robot.links.len()).filter(|&i| self.robot.links[i].gear > 0.0)
    }

    pub fn action_size(&self) -> usize {
        match self.task {
            Task::Imitate => IMITATE_ACTIONS,
            Task::GetUp => robot::GETUP_JOINTS.len(),
            Task::Walk3d => WALK3D_ACTIONS,
            Task::GetUp3d | Task::GetUp3dMimic => walker3d::GETUP_JOINTS.len(),
            _ => self.motors().count(),
        }
    }

    /// Starts a new episode from a slightly random state fixed by `seed`. Returns the first observation.
    pub fn reset(&mut self, seed: u64) -> Vec<f64> {
        let mut rng = Rng::new(seed);
        let mut r = match self.task {
            Task::Balance => robot::cart_pole(),
            Task::Hop => robot::hopper(),
            Task::Reach => robot::arm(),
            Task::Imitate | Task::GetUp => robot::walker(),
            // Anywhere in the stride, at any walking pace.
            // A quarter of the time standing still, so it practises standing and stepping off
            // (as the planar walker's training starts some episodes standing); otherwise
            // anywhere in the stride, at any walking pace.
            Task::Walk3d if rng.uniform() < -0.5 => walker3d::walker3d_standing(), // uniform in [-1, 1)
            Task::GetUp3d | Task::GetUp3dMimic => walker3d::walker3d_standing(),
            Task::Walk3d => {
                let pace = WALKING_PACE.0
                    + (WALKING_PACE.1 - WALKING_PACE.0) * (0.5 + 0.5 * rng.uniform()).powi(2);
                walker3d::walker3d_in_stride(pace, 0.5 + 0.5 * rng.uniform())
            }
        };
        // The agent drives the motors, not the built-in controller; except when imitating,
        // where it corrects the controller.
        if self.task != Task::Walk3d {
            r.controller = None;
        }
        self.pace = r.command;
        self.turn = (0.0, 0.0);
        match self.task {
            Task::Balance => r.q[1] = 0.0, // upright
            Task::Hop => r.q[1] = 1.0,     // standing on the ground
            Task::GetUp3d => {
                // Half the time from a fall; a quarter crouched (a deep squat or less, leaning
                // over the feet) and a quarter standing but jostled, leaning and moving: the
                // last part of getting up, and staying up, which from falls alone it reached
                // too rarely to learn.
                let start = rng.uniform();
                if start < 0.0 {
                    let poses = walker3d::fallen_poses();
                    r.q =
                        poses[(0.5 * (rng.uniform() + 1.0) * poses.len() as f64) as usize].clone();
                    r.qd.iter_mut().for_each(|v| *v = 0.0);
                } else if start < 0.5 {
                    let depth = 0.65 + 0.35 * rng.uniform();
                    walker3d::crouch(&mut r, depth, -0.45 + 0.25 * rng.uniform());
                    r.q[walker3d::ROLL] = 0.1 * rng.uniform();
                    r.qd[0] = 0.3 * rng.uniform();
                    r.qd[2] = 0.3 * rng.uniform();
                } else {
                    r.q[walker3d::ROLL] = 0.15 * rng.uniform();
                    r.q[walker3d::TORSO] = 0.25 * rng.uniform();
                    r.qd[0] = 0.6 * rng.uniform();
                    r.qd[2] = 0.6 * rng.uniform();
                }
                r.controller = Some(walker3d::get_up);
                r.adjust = walker3d::GETUP_JOINTS.iter().map(|&j| r.q[j]).collect();
            }
            Task::GetUp3dMimic => {
                // A random moment of a random get-up, moving as the capture was (reference
                // state initialisation), lifted clear of the floor.
                let clips = walker3d::getup_clips();
                let c = ((0.5 * (rng.uniform() + 1.0)) * clips.len() as f64) as usize;
                let k = ((0.5 * (rng.uniform() + 1.0)) * 0.9 * clips[c].len() as f64) as usize;
                let (now, next) = (
                    walker3d::clip_frame(&clips[c], k),
                    walker3d::clip_frame(&clips[c], k + 1),
                );
                for i in 1..22 {
                    r.q[i] = now[i];
                    r.qd[i] = (next[i] - now[i]) * 60.0;
                }
                r.q[2] = 0.0;
                r.qd[0] = (next[0] - now[0]) * 60.0;
                r.qd[2] = (next[2] - now[2]) * 60.0;
                let low = walker3d::lowest(&r);
                if low < 0.0 {
                    r.q[1] -= low;
                }
                r.controller = Some(walker3d::get_up);
                r.adjust = walker3d::GETUP_JOINTS.iter().map(|&j| r.q[j]).collect();
                self.clip = (c, k);
            }
            Task::GetUp => {
                // One of the falls, jostled a little, at rest.
                let poses = robot::fallen_poses();
                r.q = poses[(0.5 * (rng.uniform() + 1.0) * poses.len() as f64) as usize].clone();
                r.qd.iter_mut().for_each(|v| *v = 0.0);
                r.controller = Some(robot::get_up);
                r.adjust = robot::GETUP_JOINTS.iter().map(|&j| r.q[j]).collect();
            }
            Task::Imitate => {
                // Start anywhere in the stride, as DeepMimic does, so every part gets practised.
                r.controller = Some(robot::imitate);
                r.adjust = vec![0.0; IMITATE_ACTIONS];
                // At any walking pace up to a brisk 1.6 m/s, anywhere in the stride; or, to
                // learn to step off, standing still: 15% of the time feet together, 15% stopped
                // mid-stride (feet apart, as `robot::mimic_walk` stands after walking).
                let pace = |rng: &mut Rng| {
                    WALKING_PACE.0 + (WALKING_PACE.1 - WALKING_PACE.0) * (0.5 + 0.5 * rng.uniform())
                };
                let start = rng.uniform();
                if start < -0.7 {
                    r.command = 0.0;
                    robot::start_in_stride(&mut r, 0.0);
                    r.command = pace(&mut rng);
                } else if start < -0.4 {
                    r.command = pace(&mut rng);
                    robot::start_in_stride(&mut r, 0.0);
                    r.qd.iter_mut().for_each(|v| *v = 0.0);
                } else {
                    r.command = pace(&mut rng);
                    robot::start_in_stride(&mut r, 0.5 + 0.5 * rng.uniform());
                }
                // Half the episodes on rough ground, from gentle to kerbs and steep slopes,
                // starting (at the height it stands at) a metre or two ahead. (With more, the
                // policy walked less like the capture on flat ground too.)
                if rng.uniform() > 0.0 {
                    let hard = 0.5 + 0.5 * rng.uniform();
                    let from = r.q[0] + 1.5 + 0.5 * rng.uniform();
                    r.terrain = course(&mut rng, from, 0.15 * hard, 0.15 * hard);
                }
                self.pace = r.command;
            }
            Task::Walk3d => {}
            Task::Reach => {
                let target = Vec3::new(
                    0.7 + 0.2 * rng.uniform(),
                    0.8 + 0.3 * rng.uniform(),
                    0.4 * rng.uniform(),
                );
                r.target = Some(target);
            }
        }
        for i in 0..r.q.len() {
            r.q[i] += 0.02 * rng.uniform();
            r.qd[i] += 0.02 * rng.uniform();
        }
        self.robot = r;
        self.steps = 0;
        (self.rng, self.shove_left) = (rng, 0);
        self.observe()
    }

    pub fn observe(&self) -> Vec<f64> {
        let r = &self.robot;
        match self.task {
            Task::Balance => {
                let angle = (r.q[1] + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
                    - std::f64::consts::PI;
                vec![r.q[0], r.qd[0], angle, r.qd[1]]
            }
            // The hopper's x position is left out, so a policy cannot depend on where it is.
            Task::Hop => r.q[1..].iter().chain(&r.qd).copied().collect(),
            Task::Imitate => robot::walk_obs(r),
            Task::GetUp => robot::getup_obs(r),
            Task::Walk3d => walker3d::walk3d_obs(r),
            Task::GetUp3d => walker3d::getup_obs(r),
            Task::GetUp3dMimic => {
                let goal = self.reference(6);
                let mut obs = walker3d::getup_obs(r);
                obs.extend(walker3d::GETUP_JOINTS.iter().map(|&j| goal[j]));
                obs.push(goal[1]);
                // The capture's up, in the torso's own frame, as `getup_obs` gives its own.
                let (yaw, roll, pitch) = (goal[3], goal[4], goal[5]);
                let up = glam::DQuat::from_euler(glam::EulerRot::YXZ, yaw, roll, pitch) * Vec3::Y;
                let torso = r.frames(&r.q)[walker3d::TORSO].1;
                obs.extend((torso.inverse() * up).to_array());
                obs
            }
            Task::Reach => {
                let offset = r.target.unwrap() - self.tip();
                r.q.iter()
                    .chain(&r.qd)
                    .copied()
                    .chain(offset.to_array())
                    .collect()
            }
        }
    }

    /// The imitated get-up's frame `ahead` frames on from now.
    fn reference(&self, ahead: usize) -> [f64; 22] {
        let clip = &walker3d::getup_clips()[self.clip.0];
        walker3d::clip_frame(clip, self.clip.1 + self.steps as usize + ahead)
    }

    fn tip(&self) -> Vec3 {
        let (o, rot) = *self.robot.frames(&self.robot.q).last().unwrap();
        o + rot * ARM_TIP
    }

    /// Applies `action` for one control period.
    pub fn step(&mut self, action: &[f64]) -> Step {
        assert_eq!(
            action.len(),
            self.action_size(),
            "action needs one entry per motor"
        );
        // NaN would poison the whole state; treat it as no command.
        let clean = |a: f64| if a.is_nan() { 0.0 } else { a.clamp(-1.0, 1.0) };
        if self.task == Task::GetUp {
            self.robot.adjust = action
                .iter()
                .zip(robot::GETUP_RANGE)
                .map(|(&a, (lo, hi))| lo + (hi - lo) * 0.5 * (clean(a) + 1.0))
                .collect();
        } else if self.task == Task::GetUp3dMimic {
            let goal = self.reference(0);
            self.robot.adjust = action
                .iter()
                .zip(walker3d::GETUP_JOINTS.iter().zip(walker3d::GETUP_RANGE))
                .map(|(&a, (&j, (lo, hi)))| (goal[j] + 0.5 * clean(a)).clamp(lo, hi))
                .collect();
        } else if self.task == Task::GetUp3d {
            self.robot.adjust = action
                .iter()
                .zip(walker3d::GETUP_RANGE)
                .map(|(&a, (lo, hi))| lo + (hi - lo) * 0.5 * (clean(a) + 1.0))
                .collect();
        } else if self.task == Task::Walk3d {
            self.robot.adjust = walk3d_adjust(action);
            // About every three seconds, half the time, a turn: 30 to 90 degrees either way, at
            // 17 to 29 degrees a second. Faster asks more twist of the hip per step than its
            // 0.6 rad allows (a step is 0.6 s); trained at up to 90 degrees a second, the policy
            // only got worse.
            if self.rng.uniform() > 1.0 - 1.0 / 90.0 && self.rng.uniform() > 0.0 {
                let angle = (1.05 + 0.55 * self.rng.uniform()) * self.rng.uniform().signum();
                self.turn = (self.robot.heading + angle, 0.4 + 0.1 * self.rng.uniform());
            }
            let (goal, rate) = self.turn;
            let heading = self.robot.heading;
            let next = heading + (goal - heading).clamp(-rate * Self::DT, rate * Self::DT);
            walker3d::steer(&mut self.robot, next);
            // A new pace about every three seconds, ramped to at 0.8 m/s²; a quarter of the time
            // a stop (`walker3d::stand`). Walking paces favour the slow (half below 0.9 m/s),
            // which it drifted sideways at, from a draw of their own: drawn from the one that
            // chose not to stop, they could only be 0.85 m/s or more.
            if self.rng.uniform() > 1.0 - 1.0 / 90.0 {
                let (u, v) = (self.rng.uniform(), self.rng.uniform());
                self.pace = if u < -0.5 {
                    0.0
                } else {
                    WALKING_PACE.0 + (WALKING_PACE.1 - WALKING_PACE.0) * (0.5 + 0.5 * v).powi(2)
                };
            }
            let change = self.pace - self.robot.command;
            self.robot.command += change.clamp(-0.8 * Self::DT, 0.8 * Self::DT);
            // About every two seconds while walking, a shove on the chest for a fifth of a
            // second: up to 300 N forward or back and 200 N sideways.
            let standing = self.robot.memory[4] == 1.0;
            if self.shove_left == 0 && !standing && self.rng.uniform() > 1.0 - 1.0 / 60.0 {
                let torso = self.robot.frames(&self.robot.q)[walker3d::TORSO];
                let force = Vec3::new(300.0 * self.rng.uniform(), 0.0, 200.0 * self.rng.uniform());
                self.robot.external = vec![robot::Push {
                    link: walker3d::TORSO,
                    at: torso.0 + torso.1 * Vec3::Y * 0.3,
                    force,
                }];
                self.shove_left = 12;
            }
            if self.shove_left > 0 {
                self.shove_left -= 1;
                if self.shove_left == 0 {
                    self.robot.external.clear();
                }
            }
        } else if self.task == Task::Imitate {
            self.robot.adjust = action.iter().map(|&a| IMITATE_REACH * clean(a)).collect();
            // About every three seconds, asked for a new pace, which the request ramps to at
            // 0.8 m/s², about as quickly as people change pace: so it learns to speed up, slow
            // down, and (a quarter of the time) stop, arriving at a footfall the standing
            // controller can hold (`robot::imitate` hands over to it).
            if self.rng.uniform() > 1.0 - 1.0 / 90.0 {
                let u = self.rng.uniform();
                self.pace = if u < -0.5 {
                    0.0
                } else {
                    WALKING_PACE.0 + (WALKING_PACE.1 - WALKING_PACE.0) * (0.5 + 0.5 * u)
                };
            }
            let change = self.pace - self.robot.command;
            self.robot.command += change.clamp(-0.8 * Self::DT, 0.8 * Self::DT);
            // About every two seconds, a shove of up to 300 N either way on the chest for a
            // fifth of a second, so the policy learns to recover as well as to walk.
            let standing = self.robot.memory[4] == 1.0;
            if self.shove_left == 0 && !standing && self.rng.uniform() > 1.0 - 1.0 / 60.0 {
                let torso = self.robot.frames(&self.robot.q)[robot::WALKER_TORSO];
                let force = Vec3::X * 300.0 * self.rng.uniform();
                self.robot.external = vec![robot::Push {
                    link: robot::WALKER_TORSO,
                    at: torso.0 + torso.1 * Vec3::Y * 0.3,
                    force,
                }];
                self.shove_left = 12;
            }
            if self.shove_left > 0 {
                self.shove_left -= 1;
                if self.shove_left == 0 {
                    self.robot.external.clear();
                }
            }
        } else {
            let motors: Vec<usize> = self.motors().collect();
            for (&joint, &a) in motors.iter().zip(action) {
                self.robot.ctrl[joint] = clean(a);
            }
        }
        self.robot
            .step(Self::DT, if self.robot.ground { 16 } else { 8 });
        self.steps += 1;
        let r = &self.robot;
        let obs = self.observe();
        let (reward, terminated) = match self.task {
            Task::Balance => (1.0, obs[2].abs() > 0.4 || r.q[0].abs() > 2.4),
            Task::Hop => {
                let effort: f64 = action.iter().map(|a| a * a).sum();
                (
                    r.qd[0] + 1.0 - 0.001 * effort,
                    r.q[1] < 0.7 || r.q[2].abs() > 0.2,
                )
            }
            Task::Reach => (-(r.target.unwrap() - self.tip()).length(), false),
            Task::GetUp => {
                let height = (robot::hip_height(r) / 0.9).clamp(0.0, 1.0);
                let upright = 0.5 * (1.0 + r.q[robot::WALKER_TORSO].cos());
                let standing = robot::is_standing(r) as u8 as f64;
                (height * upright + standing, false)
            }
            Task::GetUp3dMimic => {
                let goal = self.reference(0);
                let pose: f64 = walker3d::GETUP_JOINTS
                    .iter()
                    .map(|&j| (r.q[j] - goal[j]).powi(2))
                    .sum();
                let (yaw, roll, pitch) = (goal[3], goal[4], goal[5]);
                let up = glam::DQuat::from_euler(glam::EulerRot::YXZ, yaw, roll, pitch) * Vec3::Y;
                let own = r.frames(&r.q)[walker3d::TORSO].1 * Vec3::Y;
                let height = r.q[1] - r.floor_height(r.q[0]);
                let reward = 0.5 * (-0.5 * pose).exp()
                    + 0.25 * (-5.0 * (own - up).length_squared()).exp()
                    + 0.25 * (-10.0 * (height - goal[1]).powi(2)).exp();
                let breaking = r.qd[walker3d::YAW..=walker3d::TORSO]
                    .iter()
                    .any(|v| v.abs() > 25.0)
                    || r.qd.iter().any(|v| !v.is_finite());
                (reward, breaking || height < goal[1] - 0.35)
            }
            Task::GetUp3d => {
                let height = ((r.q[1] - r.floor_height(r.q[0])) / 0.9).clamp(0.0, 1.0);
                let upright = 0.5 * (1.0 + walker3d::uprightness(r));
                let standing = walker3d::is_standing(r) as u8 as f64;
                // A safety net: the root is kept clear of its hinges' lock
                // (`walker3d::keep_clear_of_lock`), but should it spin wildly or the numbers
                // break, the episode ends. (Only the root's spin: the light feet flick fast.)
                let breaking = r.qd[walker3d::YAW..=walker3d::TORSO]
                    .iter()
                    .any(|v| v.abs() > 25.0)
                    || r.qd.iter().any(|v| !v.is_finite());
                // Nearly up, it is paid twice as much for being still: passing through standing
                // at speed left it moving too fast to stay up, and the bonus alone did not teach
                // it to stop. Only nearly up: paid for stillness lying down too, it learned to
                // lie still rather than try to get up.
                let up = height * upright;
                let still = (-4.0 * (r.qd[0].powi(2) + r.qd[2].powi(2))).exp();
                let still = if up > 0.7 { still } else { 0.0 };
                (up * (1.0 + still) + standing, breaking)
            }
            Task::Walk3d => {
                let planar = r.shadow.as_ref().unwrap();
                // Standing holds its pose by itself: only stillness counts then (as `Imitate`).
                let pose = if r.memory[4] == 1.0 {
                    1.0
                } else {
                    (-10.0 * robot::imitation_error(planar)).exp()
                };
                // Speed along its heading: the stand-in's forward speed.
                let speed = (-16.0 * (planar.qd[0] - r.command).powi(2)).exp();
                // Keeping to the line it set off on, not just not sliding: a weak term for
                // sideways speed alone let it trade 0.23 m/s of steady slide for speed.
                let (z, vz, yaw) = walker3d::off_course(r);
                let straight = (-(10.0 * vz * vz + 10.0 * yaw * yaw + 2.0 * z * z)).exp();
                let fallen = r.q[1] - r.floor_height(r.q[0]) < 0.7
                    || r.q[walker3d::TORSO].abs() > 0.6
                    || r.q[walker3d::ROLL].abs() > 0.6
                    || yaw.abs() > 1.0;
                (0.35 * pose + 0.35 * speed + 0.3 * straight, fallen)
            }
            Task::Imitate => {
                // DeepMimic's reward: near 1 when the pose matches, falling off smoothly.
                // Standing still holds its pose by itself: only stillness counts then.
                let pose = if r.memory[4] == 1.0 {
                    1.0
                } else {
                    (-10.0 * robot::imitation_error(r)).exp()
                };
                let speed = (-16.0 * (r.qd[0] - r.command).powi(2)).exp();
                (
                    0.5 * pose + 0.5 * speed,
                    robot::hip_height(r) < 0.7 || r.q[robot::WALKER_TORSO].abs() > 0.6,
                )
            }
        };
        Step {
            obs,
            reward,
            terminated,
            truncated: !terminated && self.steps >= Self::MAX_STEPS,
        }
    }
}

/// Learns a linear policy (`action = weights · observation`) by hill climbing:
/// nudge the best weights at random, run an episode, keep the nudge if it did
/// at least as well. Enough for cart-pole, and small enough to watch live.
pub struct Learner {
    pub env: Env,
    best: Vec<f64>,
    /// Return (total reward) of the best episode so far.
    pub best_return: f64,
    trial: Vec<f64>,
    trial_return: f64,
    /// Episodes finished.
    pub trials: u32,
    noise: f64,
    obs: Vec<f64>,
    rng: Rng,
}

impl Learner {
    pub fn new(task: Task, seed: u64) -> Learner {
        let mut env = Env::new(task);
        let obs = env.reset(seed);
        let mut rng = Rng::new(seed);
        let trial: Vec<f64> = (0..obs.len() * env.action_size())
            .map(|_| rng.uniform())
            .collect();
        Learner {
            env,
            best: trial.clone(),
            best_return: f64::NEG_INFINITY,
            trial,
            trial_return: 0.0,
            trials: 0,
            noise: 1.0,
            obs,
            rng,
        }
    }

    /// Advances the current episode by one step; starts the next one when it ends.
    pub fn tick(&mut self) {
        let n = self.obs.len();
        let action: Vec<f64> = self
            .trial
            .chunks(n)
            .map(|w| w.iter().zip(&self.obs).map(|(w, o)| w * o).sum())
            .collect();
        let step = self.env.step(&action);
        self.trial_return += step.reward;
        self.obs = step.obs;
        if step.terminated || step.truncated {
            // Search wider after a failure, narrower after a success.
            if self.trial_return >= self.best_return {
                (self.best, self.best_return) = (self.trial.clone(), self.trial_return);
                self.noise = (self.noise / 2.0).max(0.01);
            } else {
                self.noise = (self.noise * 2.0).min(2.0);
            }
            self.trials += 1;
            self.trial = self
                .best
                .iter()
                .map(|w| w + self.noise * self.rng.uniform())
                .collect();
            self.trial_return = 0.0;
            self.obs = self.env.reset(self.trials as u64);
        }
    }
}

/// The hopper policy trained by `python/train_hopper.py`: a neural network with two
/// hidden layers of 64 tanh units, from observation to motor commands.
pub fn hop_policy(obs: &[f64]) -> Vec<f64> {
    network(include_bytes!("hop_policy.bin"), obs, 2)
}

/// The walking policy trained by `python/train_hopper.py imitate`: corrections to the
/// imitation controller's targets (`Task::Imitate`), same network shape as the hopper's.
pub fn walk_policy(obs: &[f64]) -> Vec<f64> {
    network(include_bytes!("walk_policy.bin"), obs, IMITATE_ACTIONS)
}

/// The 3D walking policy trained by `python/train_hopper.py walk3d` (`Task::Walk3d`):
/// corrections for `walker3d::drive3d`, each in [-1, 1] (scaled by `walk3d_adjust`).
pub fn walk3d_policy(obs: &[f64]) -> Vec<f64> {
    network(include_bytes!("walk3d_policy.bin"), obs, WALK3D_ACTIONS)
}

/// The get-up policy trained by `python/train_hopper.py getup` (`Task::GetUp`): a target
/// angle for each of `robot::GETUP_JOINTS`, as an action in [-1, 1].
pub fn getup_policy(obs: &[f64]) -> Vec<f64> {
    network(
        include_bytes!("getup_policy.bin"),
        obs,
        robot::GETUP_JOINTS.len(),
    )
}

/// Runs a network stored as raw little-endian f32: for each layer its weights (one row per
/// output), then its biases. Two hidden layers of 64 tanh units, then `outputs` linear ones.
fn network(stored: &[u8], obs: &[f64], outputs: usize) -> Vec<f64> {
    let mut weights = stored
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b) as f64);
    let mut x = obs.to_vec();
    for (size, squash) in [(64, true), (64, true), (outputs, false)] {
        let rows: Vec<f64> = weights.by_ref().take(size * x.len()).collect();
        assert_eq!(rows.len(), size * x.len(), "policy file is too short");
        x = rows
            .chunks(x.len())
            .zip(weights.by_ref())
            .map(|(row, bias)| row.iter().zip(&x).map(|(w, x)| w * x).sum::<f64>() + bias)
            .map(|sum| if squash { sum.tanh() } else { sum })
            .collect();
    }
    assert!(weights.next().is_none(), "policy file is too long");
    x
}

/// Runs the trained hopper policy, one episode after another, for watching and testing.
pub struct Player {
    pub env: Env,
    obs: Vec<f64>,
    /// Episodes started so far; also the seed of the current one.
    pub episode: u64,
    /// Time into the current episode, in seconds.
    pub seconds: f64,
}

impl Player {
    pub fn new(seed: u64) -> Player {
        let mut env = Env::new(Task::Hop);
        let obs = env.reset(seed);
        Player {
            env,
            obs,
            episode: seed,
            seconds: 0.0,
        }
    }

    /// Advances one control period; starts the next episode when this one ends.
    pub fn tick(&mut self) {
        let step = self.env.step(&hop_policy(&self.obs));
        self.seconds += Env::DT;
        self.obs = step.obs;
        if step.terminated || step.truncated {
            *self = Player::new(self.episode + 1);
        }
    }
}

//! WebAssembly interface for `web/index.html`. Plain C ABI, no bindings generator.

use crate::env::{Learner, Player, Task};
use crate::robot::{self, Pull, Robot};
use crate::vehicle::Car;
use crate::{Body, Joint, Quat, Shape, Vec3, World, scenes};
use std::cell::RefCell;

use scenes::Kind;

struct State {
    world: World,
    robot: Option<Robot>,
    /// Set in the learning scene, where it owns the robot being drawn and `robot` is empty.
    learner: Option<Learner>,
    /// Set in the trained-hopper scene; owns its robot in the same way.
    player: Option<Player>,
    out: Vec<f32>,
    /// Body held by the mouse. Its drag joint is always the last joint.
    grabbed: Option<usize>,
    /// Walking scene: the pace the page asks the walker for (m/s), eased toward each frame.
    pace: f64,
    /// 3D walking scene: the heading the page asks for (rad), turned toward each frame.
    heading: f64,
}

thread_local! {
    static STATE: RefCell<State> =
        RefCell::new(State { world: scenes::load(0), robot: None, learner: None, player: None, out: Vec::new(), grabbed: None, pace: robot::WALKING_SPEED, heading: 0.0 });
}

fn with<T>(f: impl FnOnce(&mut State) -> T) -> T {
    STATE.with_borrow_mut(f)
}

#[unsafe(no_mangle)]
pub extern "C" fn load(scene: u32) {
    with(|s| {
        let kind = scenes::kind(scene).unwrap_or(Kind::World);
        s.learner = (kind == Kind::Learning).then(|| Learner::new(Task::Balance, 1));
        s.player = (kind == Kind::Trained).then(|| Player::new(1));
        s.robot = match kind {
            Kind::Robot => Some(robot::demo(scene - scenes::FIRST_ROBOT_SCENE)),
            Kind::Walking => Some({
                let mut r = robot::walker();
                r.terrain = scenes::walking_course();
                r
            }),
            Kind::Walking3d => Some(crate::walker3d::walker3d()),
            _ => None,
        };
        s.world = scenes::load(scene); // empty in the robot scenes
        if kind == Kind::Crossing {
            let (world, walker) = scenes::crossing();
            (s.world, s.robot) = (world, Some(walker));
        }
        s.grabbed = None;
        s.pace = robot::WALKING_SPEED;
        s.heading = 0.0;
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn step(dt: f64) {
    with(|s| match &mut s.robot {
        // One learner step is one control period, the same length as a frame.
        None if s.learner.is_some() => s.learner.as_mut().unwrap().tick(),
        None if s.player.is_some() => s.player.as_mut().unwrap().tick(),
        Some(r) if !s.world.cars.is_empty() => scenes::step_crossing(&mut s.world, r, dt),
        // Ground contact is stiff, so robots that touch the floor take smaller steps. The
        // walker's pace eases toward the page's request at 0.8 m/s², as it was trained to.
        Some(r) => {
            r.command += (s.pace - r.command).clamp(-0.8 * dt, 0.8 * dt);
            // The 3D walker turns toward the asked heading at about 30 degrees a second: its
            // hip twists at most 0.6 rad in a step, which faster turns need more than.
            if r.links.len() == crate::walker3d::PARTS.len() {
                let next = r.heading + (s.heading - r.heading).clamp(-0.5 * dt, 0.5 * dt);
                crate::walker3d::steer(r, next);
            }
            r.step(dt, if r.ground { 16 } else { 8 })
        }
        None => s.world.step(dt),
    })
}

/// Returns a pointer to `[bodies, joints, energy]`, then per body
/// `[pos xyz, quat xyzw, shape (0 plane, 1 sphere, 2 box, 3 wheel, 4 capsule), size xyz]`,
/// then per joint the two anchor positions. Wheels are drawn only (they are not bodies):
/// size is (radius, half width, radius) and the axle is the local y axis.
#[unsafe(no_mangle)]
pub extern "C" fn state() -> *const f32 {
    with(|s| {
        let w = &s.world;
        // What to draw: the world's bodies, or the ground plus the robot's links and its target.
        let drawn = |(pos, rot, shape): (Vec3, Quat, Shape)| match shape {
            Shape::Plane => (pos, rot, 0.0, Vec3::ZERO),
            Shape::Sphere(r) => (pos, rot, 1.0, Vec3::splat(r)),
            Shape::Box(h) => (pos, rot, 2.0, h),
            Shape::Capsule(r, half) => (pos, rot, 4.0, Vec3::new(r, half, r)),
        };
        let mut draw: Vec<_> = w
            .bodies
            .iter()
            .map(|b| drawn((b.pos, b.rot, b.shape)))
            .collect();
        let (radius, half_width) = Car::WHEEL_SIZE;
        for car in &w.cars {
            let wheels = car.wheel_poses(&w.bodies[car.body]);
            draw.extend(
                wheels
                    .into_iter()
                    .map(|(p, q)| (p, q, 3.0, Vec3::new(radius, half_width, radius))),
            );
        }
        let robot = s
            .learner
            .as_ref()
            .map(|l| &l.env.robot)
            .or(s.player.as_ref().map(|p| &p.env.robot))
            .or(s.robot.as_ref());
        if let Some(r) = robot {
            let mut boxes = robot::boxes(r);
            // The target goes straight after the links, ahead of any leg rods, so it keeps its colour.
            if let Some(t) = r.target {
                boxes.insert(r.links.len(), (t, Quat::IDENTITY, Shape::Sphere(0.04)));
            }
            draw.extend(boxes.into_iter().map(drawn));
        }
        let energy = robot.map_or_else(|| w.energy(), Robot::energy);
        s.out.clear();
        s.out
            .extend([draw.len() as f32, w.joints.len() as f32, energy as f32]);
        for (pos, rot, kind, size) in draw {
            let (p, q, size) = (pos.as_vec3(), rot.as_quat(), size.as_vec3());
            s.out.extend([
                p.x, p.y, p.z, q.x, q.y, q.z, q.w, kind, size.x, size.y, size.z,
            ]);
        }
        for j in &w.joints {
            let (a, b) = w.anchors(j);
            s.out.extend(a.as_vec3().to_array());
            s.out.extend(b.as_vec3().to_array());
        }
        s.out.as_ptr()
    })
}

/// Starts dragging drawn body `body` by the world point (x, y, z) on it.
#[unsafe(no_mangle)]
pub extern "C" fn grab(body: u32, x: f64, y: f64, z: f64) {
    with(|s| {
        let (a, at) = (body as usize, Vec3::new(x, y, z));
        let first = robot_drawn_from(s);
        if let Some(r) = &mut s.robot {
            if let Some(link) = a.checked_sub(first).filter(|&l| l < r.links.len()) {
                let (o, rot) = r.frames(&r.q)[link];
                r.pull = Some(Pull {
                    link,
                    local: rot.inverse() * (at - o),
                    target: at,
                });
            }
            return;
        }
        let Some(b) = s.world.bodies.get(a) else {
            return;
        };
        if b.inv_mass == 0.0 || s.grabbed.is_some() {
            return;
        }
        // A spring to the cursor, about critically damped: stiffness m·ω², ω = 30 rad/s.
        let joint = Joint {
            a,
            b: 0,
            la: b.rot.inverse() * (at - b.pos),
            lb: at,
            length: 0.0,
            compliance: b.inv_mass / 900.0,
            damping: 60.0,
        };
        s.world.joints.push(joint);
        s.grabbed = Some(a);
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn drag(x: f64, y: f64, z: f64) {
    with(|s| {
        if let Some(pull) = s.robot.as_mut().and_then(|r| r.pull.as_mut()) {
            pull.target = Vec3::new(x, y, z);
        }
        if let (Some(a), Some(j)) = (s.grabbed, s.world.joints.last_mut()) {
            j.lb = Vec3::new(x, y, z);
            s.world.bodies[a].wake();
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn release() {
    with(|s| {
        if let Some(r) = &mut s.robot {
            r.pull = None;
        }
        if s.grabbed.take().is_some() {
            s.world.joints.pop();
        }
    })
}

/// Fires a ball from (ox, oy, oz) with velocity (vx, vy, vz).
#[unsafe(no_mangle)]
pub extern "C" fn shoot(ox: f64, oy: f64, oz: f64, vx: f64, vy: f64, vz: f64) {
    with(|s| {
        if s.robot.is_some() || s.learner.is_some() || s.player.is_some() {
            return; // robots have no contact yet, so a ball would pass straight through
        }
        let mut ball = Body::new(Shape::Sphere(0.3), 4.0, Vec3::new(ox, oy, oz));
        ball.vel = Vec3::new(vx, vy, vz);
        s.world.add(ball);
    })
}

/// Learning scene: episodes finished so far.
#[unsafe(no_mangle)]
pub extern "C" fn trials() -> u32 {
    with(|s| s.learner.as_ref().map_or(0, |l| l.trials))
}

/// Learning scene: the longest the pole has stayed up, in seconds.
#[unsafe(no_mangle)]
pub extern "C" fn best_seconds() -> f64 {
    with(|s| {
        s.learner
            .as_ref()
            .map_or(0.0, |l| l.best_return.max(0.0) * crate::env::Env::DT)
    })
}

/// Trained-hopper scene: `[episode number, seconds into it, metres travelled]`.
#[unsafe(no_mangle)]
pub extern "C" fn player(field: u32) -> f64 {
    with(|s| {
        s.player.as_ref().map_or(0.0, |p| match field {
            0 => p.episode as f64,
            1 => p.seconds,
            _ => p.env.robot.q[0],
        })
    })
}

/// Car scene: keyboard driving. `throttle` and `steer` in [-1, 1]; the autopilot turns off.
#[unsafe(no_mangle)]
pub extern "C" fn drive(throttle: f64, steer: f64) {
    with(|s| {
        if let Some(car) = s.world.cars.first_mut() {
            car.drive(&s.world.bodies[car.body], throttle, steer);
        }
    })
}

/// Car scene readout: `[speed km/h, sideways acceleration in g, body roll in degrees,
/// front tyre slip angle in degrees, 1 if on autopilot, 1 if slowing for a pedestrian,
/// brake pedal 0..1, gear (-1 reverse), engine rpm, 1 if the brakes have failed]`.
#[unsafe(no_mangle)]
pub extern "C" fn car(field: u32) -> f64 {
    with(|s| {
        let Some(car) = s.world.cars.first() else {
            return 0.0;
        };
        let b = &s.world.bodies[car.body];
        let sideways = (b.rot * Vec3::Z).with_y(0.0).normalize_or_zero();
        match field {
            0 => b.vel.length() * 3.6,
            1 => car.accel.dot(sideways).abs() / 9.81,
            2 => car.roll(b).to_degrees().abs(),
            3 => {
                car.wheels[..2]
                    .iter()
                    .map(|w| w.slip.1.abs())
                    .sum::<f64>()
                    .to_degrees()
                    / 2.0
            }
            4 => car.autopilot.is_some() as u8 as f64,
            5 => car.yielding as u8 as f64,
            6 => car.brake,
            7 => car.gear as f64,
            8 => car.rpm,
            _ => car.brakes_failed as u8 as f64,
        }
    })
}

/// Walker readout: `[average speed m/s, steps taken, steps per second, pace asked for m/s,
/// standing (1) or walking (0), speed now m/s, sideways position m, then (7) getting up (2),
/// down (1) or on its feet (0), then for the 3D walker (8) speed along its heading m/s,
/// (9) how far off its line m, (10) which way it faces (degrees)]`.
#[unsafe(no_mangle)]
pub extern "C" fn walker(field: u32) -> f64 {
    with(|s| {
        s.robot.as_ref().map_or(0.0, |r| {
            let time = r.time.max(1.0);
            match field {
                0 => r.q[0] / time,
                1 => r.memory[2],
                2 => r.memory[2] / time,
                3 => r.command,
                4 => r.memory[4],
                5 => r.qd[0],
                // 2 getting up, 1 down (limp), 0 on its feet.
                7 if r.memory[5] > 0.0 => 2.0,
                7 => (robot::hip_height(r) < 0.6) as u8 as f64,
                // 3D walker: speed along its heading, how far off its line, which way it faces.
                8 => r.shadow.as_ref().map_or(r.qd[0], |p| p.qd[0]),
                9 => crate::walker3d::off_course(r).0,
                10 => r.q[crate::walker3d::YAW].to_degrees(),
                _ => r.q[2],
            }
        })
    })
}

/// The walker's floor profile, for drawing: point count, then point `i`'s x (`coord` 0) or
/// height (1).
#[unsafe(no_mangle)]
pub extern "C" fn terrain(i: u32, coord: u32) -> f64 {
    with(|s| {
        let Some(r) = &s.robot else { return 0.0 };
        match r.terrain.get(i as usize) {
            _ if coord > 1 => r.terrain.len() as f64,
            Some(p) => p[coord as usize],
            None => 0.0,
        }
    })
}

/// 3D walking scene: turn the asked heading by `angle` (rad, positive to the left).
#[unsafe(no_mangle)]
pub extern "C" fn turn(angle: f64) {
    with(|s| s.heading += angle)
}

/// Walking scene: the pace to walk at (m/s); 0 stands still.
#[unsafe(no_mangle)]
pub extern "C" fn set_pace(speed: f64) {
    with(|s| s.pace = speed.clamp(0.0, crate::env::WALKING_PACE.1))
}

/// Index in `state()`'s list of the robot's first link: it is drawn after the world's
/// bodies and the cars' wheels (in robot scenes, just the ground).
fn robot_drawn_from(s: &State) -> usize {
    s.world.bodies.len() + 4 * s.world.cars.len()
}

/// `robot_drawn_from` for the page, which draws the walker's links as a person.
#[unsafe(no_mangle)]
pub extern "C" fn robot_first_drawn() -> u32 {
    with(|s| robot_drawn_from(s) as u32)
}

/// What scene `id` runs, as `scenes::Kind` (0 world, 1 robot, 2 learning, 3 trained hopper,
/// 4 car, 5 walking, 6 crossing, 7 walking in 3D), or `u32::MAX` past the last scene. The page checks its
/// scene list against this.
#[unsafe(no_mangle)]
pub extern "C" fn scene_kind(id: u32) -> u32 {
    scenes::kind(id).map_or(u32::MAX, |k| k as u32)
}

/// Which body part walker link `link` is, as `robot::Part` (0 is not drawn).
#[unsafe(no_mangle)]
pub extern "C" fn walker_part(link: u32) -> u32 {
    with(|s| {
        let three_d = s
            .robot
            .as_ref()
            .is_some_and(|r| r.links.len() == crate::walker3d::PARTS.len());
        let parts: &[robot::Part] = if three_d {
            &crate::walker3d::PARTS
        } else {
            &robot::WALKER_PARTS
        };
        parts.get(link as usize).map_or(0, |&p| p as u32)
    })
}

/// Crossing scene: start it again with the car's brakes failed (1), timed to reach the
/// person (`scenes::crossing_brakes_failed`), or as normal (0).
#[unsafe(no_mangle)]
pub extern "C" fn fail_brakes(failed: u32) {
    with(|s| {
        let (world, walker) = if failed != 0 {
            scenes::crossing_brakes_failed()
        } else {
            scenes::crossing()
        };
        (s.world, s.robot) = (world, Some(walker));
    })
}

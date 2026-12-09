//! Checks the joint-coordinate robot dynamics and the demo controllers.

use glam::{DVec3 as Vec3, dvec3};
use physics_simulator::robot::{
    self, ARM_TIP, JointKind, Link, Pull, Robot, WALKER_TORSO as TORSO,
};
use std::f64::consts::{PI, TAU};

const DT: f64 = 1.0 / 60.0;

fn run(r: &mut Robot, seconds: f64) {
    for _ in 0..(seconds / DT).round() as usize {
        r.step(DT, 8);
    }
}

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual} is not within {tolerance} of {expected}"
    );
}

#[test]
fn bar_pendulum_has_the_textbook_period() {
    // A uniform bar of length 2 hinged at one end: T = 2π√(I/(m g d)).
    let half = dvec3(0.02, 1.0, 0.02);
    let bar = Link::new(
        None,
        JointKind::Hinge,
        Vec3::Z,
        Vec3::ZERO,
        -Vec3::Y,
        half,
        1.0,
    );
    let pivot_inertia = bar.inertia.z + 1.0;
    let mut r = Robot::new(vec![bar]);
    let amplitude = 0.1_f64;
    r.q[0] = amplitude;
    let (mut crossings, mut last) = (Vec::new(), r.q[0]);
    while crossings.len() < 3 {
        r.step(DT / 10.0, 1);
        if r.q[0] * last < 0.0 {
            crossings.push(r.time - DT / 10.0 * r.q[0] / (r.q[0] - last));
        }
        last = r.q[0];
    }
    let expected = TAU * (pivot_inertia / 9.81).sqrt() * (1.0 + amplitude * amplitude / 16.0);
    close(crossings[2] - crossings[0], expected, expected * 1e-4);
}

#[test]
#[allow(clippy::needless_range_loop)] // reads as the matrix it checks
fn mass_matrix_is_symmetric() {
    let r = robot::arm();
    let m = r.mass_matrix(&[0.3, -0.8, 1.1, 0.4]);
    for i in 0..4 {
        for j in 0..4 {
            close(m[i][j], m[j][i], 1e-12);
        }
    }
}

#[test]
fn free_motion_conserves_energy() {
    // Chaotic double pendulum, and a cart-pole with the motor off (exercises the slide joint).
    let mut cart = robot::cart_pole();
    cart.controller = None;
    cart.q[1] = 2.0;
    for mut r in [robot::double_pendulum(), cart] {
        let e0 = r.energy();
        run(&mut r, 20.0);
        close(r.energy(), e0, 1e-5 * e0.abs().max(1.0));
    }
}

#[test]
fn cart_pole_swings_up_balances_and_recovers_from_a_shove() {
    let mut r = robot::cart_pole();
    let upright = |r: &Robot| ((r.q[1] + PI).rem_euclid(TAU) - PI).abs();
    run(&mut r, 15.0);
    assert!(
        upright(&r) < 0.02,
        "pole is {} rad from upright after swing-up",
        upright(&r)
    );
    close(r.q[0], 0.0, 0.1);
    // Drag the pole tip half a metre sideways for a moment, then let go.
    r.pull = Some(Pull {
        link: 1,
        local: Vec3::Y,
        target: dvec3(r.q[0] + 0.5, 2.2, 0.0),
    });
    run(&mut r, 0.3);
    r.pull = None;
    run(&mut r, 15.0);
    assert!(
        upright(&r) < 0.02,
        "pole is {} rad from upright after the shove",
        upright(&r)
    );
    close(r.q[0], 0.0, 0.1);
}

#[test]
fn arm_tip_follows_the_moving_target() {
    let mut r = robot::arm();
    run(&mut r, 3.0);
    for _ in 0..(10.0 / DT) as usize {
        r.step(DT, 8);
        let (o, rot) = r.frames(&r.q)[3];
        let error = (o + rot * ARM_TIP).distance(r.target.unwrap());
        assert!(
            error < 0.05,
            "tip is {error} m from the target at t = {}",
            r.time
        );
    }
}

#[test]
fn dropped_box_comes_to_rest_on_the_ground() {
    let half = dvec3(0.2, 0.1, 0.2);
    let mut r = Robot::new(vec![Link::new(
        None,
        JointKind::Slide,
        Vec3::Y,
        Vec3::ZERO,
        Vec3::ZERO,
        half,
        2.0,
    )]);
    r.ground = true;
    r.q[0] = 1.0;
    for _ in 0..(3.0 / DT) as usize {
        r.step(DT, 16);
    }
    close(r.q[0], 0.1, 0.002);
    close(r.qd[0], 0.0, 0.01);
}

#[test]
fn hopper_travels_between_its_marks_without_falling() {
    let mut r = robot::hopper();
    let (mut hops, mut was_up) = (0, false);
    for frame in 0..(25.0 / DT) as usize {
        // A sideways shove on the body partway through (about 1 m/s) must not topple it.
        r.pull = (frame / 60 == 12 && frame % 60 < 18).then(|| Pull {
            link: 2,
            local: Vec3::ZERO,
            target: dvec3(r.q[0] - 0.05, r.q[1], 0.0),
        });
        r.step(DT, 16);
        assert!(
            r.q[1] > 0.7 && r.q[2].abs() < 0.6,
            "fell at t = {}: height {}, pitch {}",
            r.time,
            r.q[1],
            r.q[2]
        );
        let up = r.q[1] > 1.02;
        hops += (was_up && !up) as u32;
        was_up = up;
        // The goal is x = +2 for the first 10 s, then x = -2 for the next 10.
        if frame == 10 * 60 {
            assert!(r.q[0] > 1.5, "only reached x = {} going right", r.q[0]);
        }
        if frame == 20 * 60 {
            assert!(r.q[0] < -1.5, "only reached x = {} going left", r.q[0]);
        }
    }
    assert!(hops >= 30, "only {hops} hops in 25 s");
}

#[test]
fn joint_limit_stops_a_motor_driving_past_it() {
    let mut slider = Link::new(
        None,
        JointKind::Slide,
        Vec3::X,
        Vec3::ZERO,
        Vec3::ZERO,
        dvec3(0.1, 0.1, 0.1),
        1.0,
    );
    (slider.gear, slider.range, slider.damping) = (50.0, Some((-0.5, 0.5)), 5.0);
    let mut r = Robot::new(vec![slider]);
    r.gravity = Vec3::ZERO;
    r.ctrl[0] = 1.0;
    run(&mut r, 3.0);
    // Rests where the limit spring balances the motor: 50 N / 20000 N/m past the limit.
    close(r.q[0], 0.5 + 50.0 / 2.0e4, 1e-3);
}

#[test]
fn motor_force_falls_to_zero_at_its_free_speed() {
    let mut slider = Link::new(
        None,
        JointKind::Slide,
        Vec3::X,
        Vec3::ZERO,
        Vec3::ZERO,
        dvec3(0.1, 0.1, 0.1),
        1.0,
    );
    (slider.gear, slider.free_speed) = (50.0, 2.0);
    let mut r = Robot::new(vec![slider]);
    r.gravity = Vec3::ZERO;
    r.ctrl[0] = 1.0;
    // From rest the full 50 N acts on 1 kg; at half the free speed, half of it.
    close(r.accelerations(&[0.0], &[0.0])[0], 50.0, 1e-9);
    close(r.accelerations(&[0.0], &[1.0])[0], 25.0, 1e-9);
    // Braking is not weakened by speed, and above the free speed the motor can only brake.
    r.ctrl[0] = -1.0;
    close(r.accelerations(&[0.0], &[1.0])[0], -50.0, 1e-9);
    r.ctrl[0] = 1.0;
    close(r.accelerations(&[0.0], &[3.0])[0], -25.0, 1e-9);
    close(r.accelerations(&[0.0], &[9.0])[0], -50.0, 1e-9);
    // Driven flat out with nothing in the way, it approaches the free speed and stays there.
    run(&mut r, 2.0);
    close(r.qd[0], 2.0, 1e-6);
}

#[test]
fn walker_walks_at_human_speed_and_cadence() {
    let mut r = robot::walker();
    for _ in 0..(15.0 / DT) as usize {
        r.step(DT, 16);
        assert!(
            r.q[1] > 0.7 && r.q[TORSO].abs() < 0.5,
            "fell at t = {:.1}: hip height {}, torso pitch {}",
            r.time,
            r.q[1],
            r.q[TORSO]
        );
    }
    // People walk at about 1.2 to 1.4 m/s, 1.8 to 2 steps per second, 0.6 to 0.75 m a step.
    // The captured person (CMU subject 07) stepped quicker and shorter than most, 2.26 steps a
    // second at 1.36 m/s, so the walker copying them may too.
    let (speed, cadence) = (r.q[0] / r.time, r.memory[2] / r.time);
    let stride = r.q[0] / r.memory[2];
    println!("{speed:.2} m/s, {cadence:.2} steps/s, {stride:.2} m a step");
    assert!((1.0..1.5).contains(&speed), "{speed:.2} m/s");
    assert!((1.6..2.4).contains(&cadence), "{cadence:.2} steps/s");
    assert!((0.5..0.8).contains(&stride), "{stride:.2} m a step");
}

#[test]
fn walker_recovers_from_shoves_both_ways() {
    for shove in [0.06, -0.06] {
        let mut r = robot::walker();
        for frame in 0..(12.0 / DT) as usize {
            // About 250 N on the chest for 0.2 s, 5 s in.
            r.pull = (300..312).contains(&frame).then(|| Pull {
                link: TORSO,
                local: dvec3(0.0, 0.3, 0.0),
                target: dvec3(r.q[0] + shove, r.q[1] + 0.3, 0.0),
            });
            r.step(DT, 16);
            // A forward shove makes it lunge, hips down to about 0.67 m, then recover; below
            // 0.55 m it would be collapsing.
            assert!(
                r.q[1] > 0.55 && r.q[TORSO].abs() < 0.6,
                "shove {shove}: fell at t = {:.1}",
                r.time
            );
        }
        assert!(
            r.qd[0] > 0.3 || r.q[0] > 8.0,
            "shove {shove}: stopped walking forward"
        );
    }
}

#[test]
fn knocked_down_walker_gets_up_and_walks_on() {
    // Hard shoves, either way, knock it over mid-walk (the harder ones throw it off its
    // feet). It goes limp, comes to rest (stiff joint dampers on the light feet once made a
    // fallen body slide off faster and faster, and the get-up only starts from rest), gets
    // up with the trained policy, and walks on. Where a fall leaves it differs chaotically
    // with the shove, and from some it takes a second attempt, so 3 of 4 must make it.
    let walked_on = [1.0, -1.0, 1.5, -1.5]
        .iter()
        .filter(|&&shove| {
            let mut r = robot::walker();
            let (mut fell, mut x20) = (false, 0.0);
            for frame in 0..(30.0 / DT) as usize {
                r.pull = (240..250).contains(&frame).then(|| Pull {
                    link: TORSO,
                    local: dvec3(0.0, 0.3, 0.0),
                    target: dvec3(r.q[0] + shove, r.q[1] + 0.3, 0.0),
                });
                r.step(DT, 16);
                assert!(r.q.iter().chain(&r.qd).all(|v| v.is_finite()));
                fell |= robot::hip_height(&r) < 0.5;
                if frame == (20.0 / DT) as usize {
                    x20 = r.q[0];
                }
            }
            println!(
                "shove {shove}: fell {fell}, walked {:.1} m in the last 10 s",
                r.q[0] - x20
            );
            fell && r.q[0] - x20 > 8.0
        })
        .count();
    assert!(walked_on >= 3, "only {walked_on} of 4 got up and walked on");
}

#[test]
fn getup_policy_stands_from_most_falls() {
    // Each practised fall, from rest, under the trained get-up policy for 10 s.
    let standing = robot::fallen_poses()
        .iter()
        .filter(|pose| {
            let mut r = robot::walker();
            r.q = pose.to_vec();
            r.qd.iter_mut().for_each(|v| *v = 0.0);
            r.memory[5] = 1e-9; // already getting up
            r.command = 0.0; // and, once up, asked to stand
            for _ in 0..(10.0 / DT) as usize {
                r.step(DT, 16);
            }
            robot::is_standing(&r)
        })
        .count();
    println!("standing after 10 s from {standing} of 24 falls");
    assert!(standing >= 20, "stood up from only {standing} of 24 falls");
}

/// Gait measurements over seconds 5 to 15 of walking: speed, cadence, the most the knee of
/// the only foot on the ground bends, the swing knee's peak, the ankle's push-off (most
/// toe-down), toe-first landings per step, and the torso's largest tilt. `None` if it fell.
fn gait_measures(shove: f64) -> Option<[f64; 7]> {
    let sole = |r: &Robot, foot: usize| {
        let (o, rot) = r.frames(&r.q)[foot];
        let l = &r.links[foot];
        (0..4)
            .map(|k| {
                (o + rot * (l.com + l.half * dvec3([-1.0, 1.0][k & 1], -1.0, [-1.0, 1.0][k >> 1])))
                    .y
            })
            .fold(f64::INFINITY, f64::min)
    };
    let mut r = robot::walker();
    let (mut stance_knee, mut swing_knee, mut push_off, mut tilt, mut toe_first) =
        (0f64, 0f64, 0f64, 0f64, 0.0);
    let (mut was_down, mut x0, mut steps0) = ([true, true], 0.0, 0.0);
    for frame in 0..(15.0 / DT) as usize {
        r.pull = (shove != 0.0 && (300..312).contains(&frame)).then(|| Pull {
            link: TORSO,
            local: dvec3(0.0, 0.3, 0.0),
            target: dvec3(r.q[0] + shove, r.q[1] + 0.3, 0.0),
        });
        r.step(DT, 16);
        if !(r.q[1] > 0.6 && r.q[TORSO].abs() < 1.0) {
            return None;
        }
        if frame == 300 {
            (x0, steps0) = (r.q[0], r.memory[2]);
        }
        if frame < 300 {
            continue;
        }
        let down = [sole(&r, 6) < 0.005, sole(&r, 9) < 0.005];
        for (k, leg) in [(0, 4), (1, 7)] {
            if down[k] && !down[1 - k] {
                stance_knee = stance_knee.max(-r.q[leg + 1]);
            }
            if !down[k] {
                swing_knee = swing_knee.max(-r.q[leg + 1]);
            }
            if down[k] && !was_down[k] && r.q[TORSO] + r.q[leg] + r.q[leg + 1] + r.q[leg + 2] < 0.0
            {
                toe_first += 1.0;
            }
            push_off = push_off.min(r.q[leg + 2]);
        }
        was_down = down;
        tilt = tilt.max(r.q[TORSO].abs());
    }
    let steps = r.memory[2] - steps0;
    Some([
        (r.q[0] - x0) / 10.0,
        steps / 10.0,
        stance_knee,
        swing_knee,
        push_off,
        toe_first / steps.max(1.0),
        tilt,
    ])
}

#[test]
fn walker_moves_like_the_motion_capture() {
    // Joint angles close to the recorded person's through the whole step (the hand-tuned
    // SIMBICON walk it replaced was 14.6° off), knees swinging as far as people's, heel first.
    let mut r = robot::walker();
    let (mut err, mut n) = (0.0, 0.0);
    for frame in 0..(15.0 / DT) as usize {
        r.step(DT, 16);
        if frame >= 300 {
            err += robot::imitation_error(&r);
            n += 1.0;
        }
    }
    let rms = (err / n).sqrt().to_degrees();
    let [_, _, _, swing_knee, _, toe_first, tilt] = gait_measures(0.0).expect("fell");
    println!(
        "pose {rms:.1}° rms from the capture; swing knee {:.0}°, toe-first {toe_first:.2}, tilt {:.1}°",
        swing_knee.to_degrees(),
        tilt.to_degrees()
    );
    assert!(rms < 8.0, "{rms:.1}° from the capture");
    assert!(
        (50f64.to_radians()..80f64.to_radians()).contains(&swing_knee),
        "swing knee {:.0}°",
        swing_knee.to_degrees()
    );
    assert!(toe_first < 0.2, "{toe_first:.2} of landings toe first");
    assert!(
        tilt < 10f64.to_radians(),
        "torso tilts {:.1}°",
        tilt.to_degrees()
    );
}

#[test]
fn walker_steps_evenly() {
    // Every step alike, as in a person's walk: an irregular gait (long steps building up to a
    // stumble) is what looked most robotic. Step lengths after 5 s stay within 10% of their mean.
    let mut r = robot::walker();
    let (mut lengths, mut last_x, mut steps) = (vec![], 0.0, 0.0);
    for frame in 0..(25.0 / DT) as usize {
        r.step(DT, 16);
        if r.memory[2] != steps {
            if frame > 300 {
                lengths.push(r.q[0] - last_x);
            }
            (last_x, steps) = (r.q[0], r.memory[2]);
        }
    }
    let mean = lengths.iter().sum::<f64>() / lengths.len() as f64;
    for (i, l) in lengths.iter().enumerate() {
        assert!(
            (l - mean).abs() < 0.1 * mean,
            "step {i} is {l:.2} m against a mean of {mean:.2} m"
        );
    }
}

#[test]
fn walker_parts_match_its_links() {
    // The page draws each link by its listed part, so the list must follow the links:
    // same length, and every part attached to the part it belongs on.
    use robot::Part::*;
    let r = robot::walker();
    let parts = robot::WALKER_PARTS;
    assert_eq!(parts.len(), r.links.len());
    for (i, (part, link)) in parts.iter().zip(&r.links).enumerate() {
        let parent = link.parent.map(|p| parts[p]);
        let expected = match part {
            Hidden => {
                assert_eq!(link.mass, 0.0, "link {i} is hidden but has mass");
                continue;
            }
            Torso => Hidden,
            Thigh | UpperArm => Torso,
            Shin => Thigh,
            Foot => Shin,
            Forearm => UpperArm,
        };
        assert_eq!(
            parent,
            Some(expected),
            "link {i} ({part:?}) hangs off {parent:?}"
        );
    }
}

#[test]
fn ground_contact_stays_stable_at_one_step_per_frame() {
    // The ground springs are stiff (a 2 kg box on 30 kN/m corners bounces at about 40 Hz),
    // far too fast for explicit integration at 1/60 s. Solved implicitly, the box still
    // comes to rest on the floor at one step per frame.
    let half = dvec3(0.2, 0.1, 0.2);
    let mut r = Robot::new(vec![Link::new(
        None,
        JointKind::Slide,
        Vec3::Y,
        Vec3::ZERO,
        Vec3::ZERO,
        half,
        2.0,
    )]);
    r.ground = true;
    r.q[0] = 1.0;
    for _ in 0..(3.0 / DT) as usize {
        r.step(DT, 1);
        assert!(
            r.q[0].is_finite() && r.q[0] < 1.01,
            "blew up: height {}",
            r.q[0]
        );
    }
    close(r.q[0], 0.1, 0.002);
    close(r.qd[0], 0.0, 0.01);
}

#[test]
fn walker_stands_still_when_asked_and_shrugs_off_a_nudge() {
    // Asked for no speed, the walker stands on both feet, its ankles holding its centre of
    // mass over them; a nudge either way (about 120 N for 0.2 s) sways it but it stays put.
    for nudge in [0.0, 0.03, -0.03] {
        let mut r = robot::walker();
        r.command = 0.0;
        robot::start_in_stride(&mut r, 0.0);
        let x0 = r.q[0];
        let mut x8 = 0.0;
        for frame in 0..(10.0 / DT) as usize {
            if frame == 480 {
                x8 = r.q[0];
            }
            r.pull = (nudge != 0.0 && (240..252).contains(&frame)).then(|| Pull {
                link: TORSO,
                local: dvec3(0.0, 0.3, 0.0),
                target: dvec3(r.q[0] + nudge, r.q[1] + 0.3, 0.0),
            });
            r.step(DT, 16);
            assert!(r.q[1] > 0.7, "nudge {nudge}: fell at t = {:.1}", r.time);
        }
        assert_eq!(r.memory[4], 1.0, "not standing");
        assert!(
            (r.q[0] - x0).abs() < 0.3,
            "nudge {nudge}: wandered {:.2} m",
            r.q[0] - x0
        );
        // Settled: its feet grip rather than creep (measured over the last 2 s, as the joint
        // springs keep up a buzz of a few micrometres that a single reading would catch).
        let creep = (r.q[0] - x8) / 2.0;
        assert!(
            creep.abs() < 0.01,
            "nudge {nudge}: still moving at {creep:.3} m/s"
        );
    }
}

#[test]
fn walker_follows_the_pace_it_is_asked_for() {
    // From a slow stroll to a brisk walk: the speed it settles to matches the request.
    for pace in [0.8, 1.36, 1.6] {
        let mut r = robot::walker();
        r.command = pace;
        robot::start_in_stride(&mut r, 0.0);
        let mut x5 = 0.0;
        for frame in 0..(12.0 / DT) as usize {
            r.step(DT, 16);
            assert!(r.q[1] > 0.7, "pace {pace}: fell at t = {:.1}", r.time);
            if frame == 300 {
                x5 = r.q[0];
            }
        }
        let speed = (r.q[0] - x5) / 7.0;
        println!("asked {pace:.2} m/s, walked {speed:.2}");
        assert!(
            (speed - pace).abs() < 0.2,
            "asked {pace:.2} m/s, walked {speed:.2}"
        );
    }
}

#[test]
fn walker_stops_and_sets_off_again() {
    // Walking, then asked to stop (the request easing off at 0.8 m/s², as the crossing does),
    // then to walk on: it slows, stands on both feet, and steps off again without falling.
    let mut r = robot::walker();
    let (mut stood, mut walked_again, mut x) = (false, false, 0.0);
    for frame in 0..(16.0 / DT) as usize {
        let wanted = if (180..480).contains(&frame) {
            0.0
        } else {
            robot::WALKING_SPEED
        };
        r.command += (wanted - r.command).clamp(-0.8 * DT, 0.8 * DT);
        r.step(DT, 16);
        assert!(r.q[1] > 0.7, "fell at t = {:.1}", r.time);
        // Standing: in its standing mode, and moved under 2 cm in the last half second.
        if frame == 440 {
            x = r.q[0];
        }
        stood |= frame == 470 && r.memory[4] == 1.0 && (r.q[0] - x).abs() < 0.02;
        walked_again |= frame > 800 && r.qd[0] > 1.0;
    }
    assert!(stood, "had not come to a stand by t = 7.8 s");
    assert!(walked_again, "did not walk on");
}

#[test]
fn walker_crosses_uneven_ground() {
    // Random courses of slopes up to 8% and steps up to 5 cm up or down, and the crossing's
    // pavement with its dropped kerbs: the walker, trained on flat ground, walks 15 s of each.
    use physics_simulator::env::{Rng, course};
    let course = |seed| course(&mut Rng::new(seed), 3.0, 0.08, 0.05);
    let pavement = physics_simulator::scenes::pavement()
        .iter()
        .map(|[x, y]| [x - 22.0, *y])
        .collect();
    for (name, terrain) in (0..5)
        .map(|s| (format!("course {s}"), course(s)))
        .chain([("pavement".into(), pavement)])
    {
        let mut r = robot::walker();
        r.terrain = terrain;
        robot::start_in_stride(&mut r, 0.0);
        for _ in 0..(15.0 / DT) as usize {
            r.step(DT, 16);
            assert!(
                robot::hip_height(&r) > 0.7 && r.q[TORSO].abs() < 0.6,
                "{name}: fell at t = {:.1}",
                r.time
            );
        }
        assert!(r.q[0] > 15.0, "{name}: only {:.1} m in 15 s", r.q[0]);
    }
}

#[test]
fn walker_in_3d_turns() {
    // Asked after 4 s to turn 90 degrees left, 90 right, or right round, the course turning at
    // 0.5 rad/s (0.4 for the U-turn, about as a person walking would): it ends facing the new
    // way and on the new line, without falling. Its policy never practised turning: its
    // course is a heading and a line (`walker3d::steer`), and it walks along whichever.
    use physics_simulator::walker3d::{self, ROLL, TORSO};
    use std::f64::consts::{FRAC_PI_2, PI};
    for (goal, rate) in [(FRAC_PI_2, 0.5), (-FRAC_PI_2, 0.5), (PI, 0.4)] {
        let mut r = walker3d::walker3d();
        let mut heading: f64 = 0.0;
        for frame in 0..(14.0 / DT) as usize {
            if frame > 240 {
                heading += (goal - heading).clamp(-rate * DT, rate * DT);
                walker3d::steer(&mut r, heading);
            }
            r.step(DT, 16);
            assert!(
                r.q[1] > 0.7 && r.q[TORSO].abs() < 0.6 && r.q[ROLL].abs() < 0.6,
                "fell turning to {goal:.2} at t = {:.1}",
                r.time
            );
        }
        let (offset, _, facing) = walker3d::off_course(&r);
        println!("turned to {goal:.2}: facing {facing:.2} rad off, {offset:.2} m off the line");
        assert!(
            facing.abs() < 0.2,
            "facing {facing:.2} rad off after turning to {goal:.2}"
        );
        assert!(
            offset.abs() < 0.5,
            "{offset:.2} m off the line after turning to {goal:.2}"
        );
    }
}

#[test]
fn walker_in_3d_steps_off_from_standing() {
    // Standing still, feet together, then asked to walk: it first slides its weight over one
    // foot and stands on it, the other lifted, then steps off from there. (Lifting a foot
    // still bearing half the weight kicked the other leg out from under it: before it learned
    // to stand on one leg it never took a step.)
    use physics_simulator::walker3d::{self, LEGS, ROLL, TORSO};
    let mut r = walker3d::walker3d_standing();
    r.controller = Some(walker3d::mimic3d);
    let mut on_one_leg = 0.0;
    for frame in 0..(12.0 / DT) as usize {
        if frame >= 120 {
            r.command = (r.command + 0.8 * DT).min(robot::WALKING_SPEED);
        }
        r.step(DT, 16);
        let frames = r.frames(&r.q);
        let foot_up = LEGS.iter().any(|&leg| frames[leg + 5].0.y > 0.09);
        if r.memory[4] == 1.0 && foot_up {
            on_one_leg += DT;
        }
        assert!(
            r.q[1] > 0.7 && r.q[TORSO].abs() < 0.6 && r.q[ROLL].abs() < 0.6,
            "fell stepping off at t = {:.1}",
            r.time
        );
    }
    println!(
        "stood on one leg {on_one_leg:.2} s, then walked to x = {:.1} m in {} steps, {:.2} m aside",
        r.q[0], r.memory[2], r.q[2]
    );
    assert!(
        on_one_leg > 0.05,
        "never stood on one leg before stepping off"
    );
    assert!(r.q[0] > 8.0, "walked only {:.1} m", r.q[0]);
    assert!(r.q[2].abs() < 0.5, "{:.2} m aside", r.q[2]);
}

#[test]
fn walker_takes_kerbs_and_steep_slopes() {
    // It sees the floor ahead (`robot::walk_obs`) and trained on random courses of steps and
    // slopes, so it lifts its feet for a step up and leans back down a steep hill; a kerb
    // ahead, its swing leg also lifts partway as a captured person's did stepping up a stair
    // (`mocap_step_up`). Each case with the step or slope starting at four points of the
    // stride, as where a foot lands decides a lot; a pass is 10 s walked without falling.
    // (Trained on flat ground only, it managed 4 of 12 steps up of 8-12 cm, 9 of 12 down, 2
    // of 8 descents; trained on steps but without the captured step up, 9 of 12 and 1 of 4
    // at 15 cm, the toe catching the kerb.)
    let walks = |terrain: Vec<[f64; 2]>| {
        let mut r = robot::walker();
        r.terrain = terrain;
        robot::start_in_stride(&mut r, 0.0);
        (0..(10.0 / DT) as usize).all(|_| {
            r.step(DT, 16);
            robot::hip_height(&r) > 0.7 && r.q[TORSO].abs() < 0.6
        })
    };
    let at = [2.5, 3.0, 3.5, 4.0];
    let passes =
        |make: &dyn Fn(f64) -> Vec<[f64; 2]>| at.iter().filter(|&&x| walks(make(x))).count();
    let step = |h: f64| move |x: f64| vec![[x, 0.0], [x + 0.01, h], [40.0, h]];
    let slope = |g: f64| move |x: f64| vec![[x, 0.0], [x + 15.0, 15.0 * g]];
    let up: usize = [0.08, 0.10, 0.12, 0.15]
        .map(|h| passes(&step(h)))
        .iter()
        .sum();
    let down: usize = [0.08, 0.10, 0.12].map(|h| passes(&step(-h))).iter().sum();
    let descents: usize = [0.12, 0.15].map(|g| passes(&slope(-g))).iter().sum();
    println!(
        "steps up 8-15 cm: {up}/16; down 8-12 cm: {down}/12; descents of 12-15%: {descents}/8"
    );
    assert!(up >= 15, "only {up} of 16 steps up");
    assert!(down >= 11, "only {down} of 12 steps down");
    assert!(descents >= 7, "only {descents} of 8 steep descents");
}

#[test]
fn walker_in_3d_walks_and_catches_itself_sideways() {
    // The 3D body, free to fall sideways and turn, under the motion-capture controller and its
    // policy trained in 3D: it walks 12 s at the captured pace, keeping fairly straight, and
    // sideways shoves (about 120 and 200 N for 0.2 s, either way, at four moments of the
    // stride) mostly make it step out and recover. (The hand-written 3D SIMBICON it replaced
    // walked 10.7 m, drifted 1.3 m and survived 12 of the 16; trained without seeing how far
    // it was off its line, the policy drifted 0.9 to 3.1 m.)
    use physics_simulator::walker3d::{self, ROLL, TORSO};
    let walk = |shove: f64, at: usize| {
        let mut r = walker3d::walker3d();
        for frame in 0..(12.0 / DT) as usize {
            r.pull = (shove != 0.0 && (at..at + 12).contains(&frame)).then(|| Pull {
                link: TORSO,
                local: dvec3(0.0, 0.3, 0.0),
                target: dvec3(r.q[0], r.q[1] + 0.3, r.q[2] + shove),
            });
            r.step(DT, 16);
            if r.q[1] < 0.7 || r.q[TORSO].abs() > 0.6 || r.q[ROLL].abs() > 0.6 {
                return None;
            }
        }
        Some((r.q[0], r.q[2]))
    };
    let (distance, drift) = walk(0.0, 0).expect("fell without being shoved");
    assert!(distance > 14.0, "only {distance:.1} m in 12 s");
    assert!(drift.abs() < 0.5, "drifted {drift:.1} m sideways");
    let shoves = [0.03, -0.03, 0.05, -0.05];
    let survived = shoves
        .iter()
        .flat_map(|&s| [300, 315, 330, 345].map(|at| walk(s, at).is_some()))
        .filter(|&ok| ok)
        .count();
    println!(
        "{distance:.1} m in 12 s, {drift:.1} m sideways; survived {survived} of 16 sideways shoves"
    );
    assert!(
        survived >= 13,
        "survived only {survived} of 16 sideways shoves"
    );
}

#[test]
fn the_3d_root_changes_chart_without_moving() {
    // The root's three hinges can be turned the other way round (`walker3d::set_chart`) to
    // keep clear of their lock: the same pose and motion, every link where it was, going the
    // way it was; and back again, the same angles.
    use physics_simulator::walker3d;
    let mut r = walker3d::walker3d();
    for _ in 0..90 {
        r.step(DT, 16);
    }
    r.qd[walker3d::YAW] += 0.7; // some spin about every axis
    r.qd[walker3d::ROLL] -= 0.4;
    let (q, frames) = (r.q.clone(), r.frames(&r.q));
    let spin = r.velocities_at(&frames);
    walker3d::set_chart(&mut r, 1);
    assert_eq!(walker3d::chart(&r), 1);
    let (frames2, spin2) = (r.frames(&r.q), r.velocities_at(&r.frames(&r.q)));
    for (i, ((a, b), (va, vb))) in frames
        .iter()
        .zip(&frames2)
        .zip(spin.iter().zip(&spin2))
        .enumerate()
    {
        if i < walker3d::TORSO {
            continue; // the massless links between the root's hinges
        }
        assert!(
            a.0.distance(b.0) < 1e-9,
            "link {i} moved {}",
            a.0.distance(b.0)
        );
        let turned = a.1.angle_between(b.1);
        assert!(turned < 1e-6, "link {i} turned {turned}");
        assert!(
            va.0.distance(vb.0) < 1e-9 && va.1.distance(vb.1) < 1e-9,
            "link {i} speed"
        );
    }
    walker3d::set_chart(&mut r, 0);
    for (a, b) in q.iter().zip(&r.q) {
        assert!((a - b).abs() < 1e-9, "angles {a} and {b}");
    }
}

#[test]
fn the_3d_walker_falls_onto_its_side_without_the_numbers_breaking() {
    // Shoved hard sideways it falls right onto its side, where the root's yaw, roll and pitch
    // hinges lock (roll 90°): limp, it changes chart there (`walker3d::keep_clear_of_lock`),
    // and comes to rest with every number finite.
    use physics_simulator::walker3d::{self, TORSO};
    for force in [700.0, -700.0, 1000.0, -1000.0] {
        let mut r = walker3d::walker3d();
        let mut most_rolled: f64 = 0.0;
        for frame in 0..(8.0 / DT) as usize {
            r.external = if (120..140).contains(&frame) {
                let torso = r.frames(&r.q)[TORSO];
                vec![robot::Push {
                    link: TORSO,
                    at: torso.0 + torso.1 * Vec3::Y * 0.3,
                    force: Vec3::Z * force,
                }]
            } else {
                vec![]
            };
            r.step(DT, 16);
            assert!(
                r.q.iter().chain(&r.qd).all(|v| v.is_finite()),
                "numbers broke"
            );
            // How near lying right on its side: the torso's sideways axis, upright.
            let side = (r.frames(&r.q)[TORSO].1 * Vec3::Z).y.abs();
            most_rolled = most_rolled.max(side);
        }
        println!("shoved {force} N: most nearly on its side {most_rolled:.2}");
        assert!(r.q[1] < 0.6, "never fell");
    }
}

#[test]
fn captured_get_ups_start_lying_and_end_standing() {
    // The human get-ups retargeted to the 3D walker (`walker3d::getup_clips`, from CMU subject
    // 140: face down, on a side, on the back) begin with the hips near the floor and end on
    // its feet, standing straight.
    use physics_simulator::walker3d;
    let clips = walker3d::getup_clips();
    assert_eq!(clips.len(), 6);
    let mut r = walker3d::walker3d_standing();
    for (c, clip) in clips.iter().enumerate() {
        assert!(
            clip[0][1] < 0.3,
            "clip {c} starts with its hips {:.2} m up",
            clip[0][1]
        );
        r.q[..22].copy_from_slice(clip.last().unwrap());
        assert!(walker3d::is_standing(&r), "clip {c} does not end standing");
    }
}

#[test]
fn the_3d_walker_stops_and_stands_still() {
    // Walking at 0.7 to 1.0 m/s, then asked to stop: it stops at a footfall, its feet a
    // stride apart and the body still moving, brakes onto the front foot and brings the rear
    // one up beside it (`walker3d::close`), coming to rest. Each pace from two points of the
    // stride; a pass is 5 s standing, still at the end, both feet flat. (Without the flat-feet
    // check and with no ankle limits it passed 42 of 48 stops standing on a foot turned over;
    // with real feet it stands in 13 of 48, mostly at the slower paces.)
    use physics_simulator::walker3d::{self, LEGS, ROLL, TORSO};
    let mut stood = 0;
    for pace in [0.7, 0.8, 0.9, 1.0] {
        for k in [0, 6] {
            let mut r = walker3d::walker3d_in_stride(pace, 0.3 + 0.06 * k as f64);
            r.controller = Some(walker3d::mimic3d);
            let mut stopped = None;
            let mut up = true;
            for frame in 0..(14.0 / DT) as usize {
                if frame == 240 + 5 * k {
                    r.command = 0.0;
                }
                r.step(DT, 16);
                if stopped.is_none() && r.memory[4] == 1.0 {
                    stopped = Some(r.time);
                }
                up &= r.q[1] > 0.7 && r.q[TORSO].abs() < 0.6 && r.q[ROLL].abs() < 0.6;
                if !up || stopped.is_some_and(|t| r.time > t + 5.0) {
                    break;
                }
            }
            let speed = r.qd[0].hypot(r.qd[2]);
            // Standing on its soles: each foot flat on the floor, not on its edge or turned over.
            let frames = r.frames(&r.q);
            let flat = LEGS
                .iter()
                .all(|&leg| (frames[leg + 5].1 * Vec3::Y).y > 0.95);
            println!(
                "{pace} m/s, start {k}: stopped {stopped:?}, up {up}, {speed:.3} m/s, flat {flat}"
            );
            if up && stopped.is_some() && speed < 0.05 && flat {
                stood += 1;
            }
        }
    }
    assert!(stood >= 3, "stood still after only {stood} of 8 stops");
}

#[test]
fn the_3d_walker_walks_on_after_stopping() {
    // Stopped with a closing step, feet side by side, and asked to walk again: it steps off
    // as from standing (weight over one foot, the other lifted) and walks on. Before the feet
    // had limits it stopped on a foot turned over and fell every time it set off.
    use physics_simulator::walker3d::{self, ROLL, TORSO};
    for (pace, k) in [(0.7, 0), (0.7, 6), (0.8, 0)] {
        let mut r = walker3d::walker3d_in_stride(pace, 0.3 + 0.06 * k as f64);
        r.controller = Some(walker3d::mimic3d);
        let mut stopped: Option<f64> = None;
        let mut from = None;
        for frame in 0..(30.0 / DT) as usize {
            if frame == 240 + 5 * k {
                r.command = 0.0;
            }
            if stopped.is_some_and(|t| r.time > t + 5.0) {
                from.get_or_insert(r.q[0]);
                r.command = (r.command + 0.8 * DT).min(robot::WALKING_SPEED);
            }
            r.step(DT, 16);
            if stopped.is_none() && r.memory[4] == 1.0 {
                stopped = Some(r.time);
            }
            assert!(
                r.q[1] > 0.7 && r.q[TORSO].abs() < 0.6 && r.q[ROLL].abs() < 0.6,
                "{pace} m/s, start {k}: fell at t = {:.1}",
                r.time
            );
            if from.is_some_and(|x| r.q[0] - x > 8.0) {
                break;
            }
        }
        let walked = from.map_or(0.0, |x| r.q[0] - x);
        assert!(
            walked > 8.0,
            "{pace} m/s, start {k}: walked on only {walked:.1} m"
        );
    }
}

#[test]
fn the_3d_walker_gets_up_from_lying_on_its_back() {
    // Lying face up, `walker3d::begin_get_up` rolls onto its front first, then crawls, kneels
    // and rises (trying again if a roll or the crawl fails): from lying flat facing any way,
    // and from the falls that ended face up.
    use physics_simulator::robot::Robot;
    use physics_simulator::walker3d::{self, TORSO};
    let mut starts: Vec<Robot> = [0.0, -2.0, 1.0, 2.5]
        .map(|facing| {
            let mut r = walker3d::walker3d_standing();
            r.q[TORSO] = std::f64::consts::FRAC_PI_2;
            r.q[3] = facing;
            r.q[1] -= walker3d::lowest(&r) - 0.002;
            r
        })
        .into();
    let face_up = [1, 2, 6, 8, 13, 20, 21, 22]; // of `fallen_poses`
    starts.extend(face_up.map(|i| {
        let mut r = walker3d::walker3d_standing();
        r.q = walker3d::fallen_poses()[i].clone();
        r
    }));
    let up: Vec<bool> = std::thread::scope(|s| {
        let runs: Vec<_> = (starts.into_iter())
            .map(|mut r| {
                s.spawn(move || {
                    walker3d::begin_get_up(&mut r);
                    for _ in 0..30 * 60 {
                        r.step(DT, 16);
                    }
                    walker3d::is_standing(&r)
                })
            })
            .collect();
        runs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert!(
        up[..4].iter().all(|&u| u),
        "lying face up, did not get up: {up:?}"
    );
    let falls = up[4..].iter().filter(|&&u| u).count();
    assert!(falls >= 7, "got up from {falls} of the 8 face-up falls");
}

#[test]
fn the_3d_walker_gets_up_from_lying_face_down() {
    // Lying face down, `walker3d::begin_get_up` crawls onto hands and knees, sits back to
    // kneel and rises: from lying flat facing any way, and from most of the falls that ended
    // face down.
    use physics_simulator::walker3d::{self, TORSO};
    for facing in [0.0, -2.0, 1.0, 2.5] {
        let mut r = walker3d::walker3d_standing();
        r.q[TORSO] = -std::f64::consts::FRAC_PI_2;
        r.q[3] = facing;
        r.q[1] -= walker3d::lowest(&r) - 0.002;
        walker3d::begin_get_up(&mut r);
        for _ in 0..30 * 60 {
            r.step(DT, 16);
        }
        assert!(
            walker3d::is_standing(&r),
            "lying facing {facing}, did not get up"
        );
    }
    let face_down = [0, 3, 4, 7, 9, 11, 15, 16, 18]; // of `fallen_poses`
    let up = face_down
        .iter()
        .filter(|&&i| {
            let mut r = walker3d::walker3d_standing();
            r.q = walker3d::fallen_poses()[i].clone();
            walker3d::begin_get_up(&mut r);
            for _ in 0..30 * 60 {
                r.step(DT, 16);
            }
            walker3d::is_standing(&r)
        })
        .count();
    assert!(up >= 6, "got up from {up} of the 9 face-down falls");
}

#[test]
fn the_3d_walker_knocked_over_while_standing_goes_limp() {
    // Standing under `drive3d` (as a rise leaves it), it is shoved over sideways. It used to
    // keep driving as if upright, so nothing kept the root clear of its lock, and after one
    // such fall from a rise the simulation blew up.
    use physics_simulator::walker3d::{self, ROLL};
    for push in [-6.0, -4.0, 4.0, 6.0] {
        let mut r = walker3d::walker3d_standing();
        r.qd[ROLL] = push;
        for _ in 0..(6.0 / DT) as usize {
            r.step(DT, 16);
        }
        assert!(
            walker3d::uprightness(&r) < 0.5,
            "shoved at {push} rad/s, it stayed up"
        );
        assert!(
            r.ctrl.iter().all(|&c| c == 0.0),
            "shoved over at {push} rad/s, it still drives its joints"
        );
        assert!(
            r.q.iter()
                .chain(&r.qd)
                .all(|v| v.is_finite() && v.abs() < 1e3),
            "shoved at {push} rad/s, the simulation blew up"
        );
    }
}

#[test]
fn the_3d_walker_rises_from_kneeling() {
    // Kneeling upright, facing any way: on one knee with the other foot forward flat, and on
    // both knees with the feet tucked under (shins level, which only works because the body's
    // ankles have no limits). `walker3d::begin_rise` brings it up to stand.
    use physics_simulator::walker3d::{self, LEGS};
    let level = -std::f64::consts::FRAC_PI_2; // a shin lying level behind its knee
    // Each leg's thigh angle in the world (forward) and knee.
    let one_knee = [(1.205, -2.036), (0.0, level)];
    let both_knees = [(level + 2.4, -2.4); 2];
    for (name, legs) in [("one knee", one_knee), ("both knees", both_knees)] {
        for facing in [0.0, -2.0, 1.0] {
            let mut r = walker3d::walker3d_standing();
            for (leg, (thigh, knee)) in LEGS.into_iter().zip(legs) {
                r.q[leg + 2] = thigh;
                r.q[leg + 3] = knee;
                r.q[leg + 4] = -(thigh + knee); // feet flat
            }
            r.q[3] = facing;
            r.q[1] -= walker3d::lowest(&r) - 0.001;
            walker3d::begin_rise(&mut r);
            for _ in 0..360 {
                r.step(DT, 16);
            }
            assert!(
                walker3d::is_standing(&r),
                "fell rising from {name}, facing {facing}: hips {:.2} m up",
                r.q[1]
            );
        }
    }
}

#[test]
fn the_3d_walker_rises_from_a_crouch_and_stands() {
    // From a crouch, shallow to deep, feet flat and the body nearly still, facing any way,
    // `walker3d::begin_rise` brings it up and hands it to the walker's standing balance.
    use physics_simulator::walker3d;
    for depth in [0.4, 0.6, 0.8] {
        for (lean, facing) in [(-0.6, 0.0), (-0.4, -2.0)] {
            let mut r = walker3d::walker3d_standing();
            walker3d::crouch(&mut r, depth, lean);
            r.q[3] = facing;
            walker3d::begin_rise(&mut r);
            for _ in 0..360 {
                r.step(DT, 16);
            }
            assert!(
                walker3d::is_standing(&r),
                "fell rising from depth {depth}, lean {lean}: hips {:.2} m up",
                r.q[1]
            );
        }
    }
}

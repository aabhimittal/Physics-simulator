# Physics-simulator

Two small physics cores in Rust, compiled to WebAssembly, with an interactive
browser demo: a robot simulator in joint coordinates with motors, and a 3D
rigid-body engine for loose objects. Inspired by [MuJoCo](https://github.com/google-deepmind/mujoco);
not a port of it (see "What this is not").

## Run the demo

Live: https://aabhimittal.github.io/Physics-simulator/ (deployed from `web/` by
`.github/workflows/pages.yml` on every push to `main`). Or locally:

```sh
python3 -m http.server -d web      # then open http://localhost:8000
```

A walking person, a car on a circular road, and the two together: the car stopping
for the person crossing. Six robot scenes: a one-legged hopper that balances by foot placement, the same
hopper run by a trained neural network, a cart-pole that swings its pole up and
balances it, a cart-pole that learns to balance while you watch, a
four-joint arm whose tip follows a moving target, and a motorless double
pendulum. Six rigid-body scenes: a block tower, a brick wall, dominoes, Newton's cradle, three double pendulums
(chaos), and the tennis racket theorem in zero gravity. Drag any object, drag
empty space to orbit, scroll to zoom, double-click to fire a ball.

Scenes are listed by what they show (people, robots, vehicles, classic physics), each with
a line on what to look for. The current scene's sheet gives its live readings (speed, body
roll, energy, sideways drift and so on, as large numbers), its controls, and how it works.
Keys: Space pauses, R resets, F fires a ball, B fails the car's brakes, 1, 2 and 3 set the
walking pace, the left and right arrows turn the 3D walker 45 degrees, H hides the panels. Light and dark themes follow the system, or the button.
The type is Atkinson Hyperlegible Next, drawn by the Braille Institute for legibility.

## Build and test

```sh
cargo test --release
rustup target add wasm32-unknown-unknown
cargo build --release --target wasm32-unknown-unknown
cp target/wasm32-unknown-unknown/release/physics_simulator.wasm web/sim.wasm
```

`web/sim.wasm` is committed so the demo runs without a toolchain. Rebuild it
after changing anything under `src/`.

`.github/workflows/ci.yml` runs on every pull request and push to `main`: `cargo fmt
--check`, `cargo clippy` with warnings as errors, the Rust and Python tests, the WebAssembly build, and, on pull requests, a
check that a change to simulation code also updates `web/sim.wasm`. The live site
(`.github/workflows/pages.yml`) builds `sim.wasm` from source, so it always matches `main`.

Scene ids live in one place, `src/scenes.rs`. The page's `SCENES` list must follow them;
it checks itself on load and logs `Scene list out of step with src/scenes.rs` to the
console if not. The walker's body parts, which the page draws as a person, come from
`robot::WALKER_PARTS`, and a test keeps that list in step with the walker's links.

## How the robot simulator works

`src/robot.rs`. A robot is a tree of links, each joined to its parent by a
hinge or a slide. The state is one number per joint, so joints cannot come apart.

- **Inverse dynamics** (recursive Newton-Euler) returns the joint forces that
  produce a given motion. Called with different inputs it also gives the mass
  matrix, the gravity and Coriolis forces, and the joint effect of a force at any point.
- **Forward dynamics** solves `M·q̈ = motor + friction − bias`, then integrates with RK4.
- **Motors** take a command in [-1, 1] scaled by the joint's `gear`. A robot's
  `controller` function sets the commands every substep (480 Hz).
- **Torque-speed limit.** A motor with a `free_speed` loses force in a straight
  line as the joint speeds up in the direction it pushes, down to zero at that
  speed; braking keeps full force. This caps its power at `gear × free_speed / 4`.
  The hopper has it (200 W hip, 560 W leg); the cart-pole and arm motors do not.

`tests/robot.rs` checks the pendulum period, mass-matrix symmetry, energy
conservation, the cart-pole swing-up and recovery, and the arm's tracking error.

- **Ground contact** is a damped spring plus friction at every box corner below the floor.
  The springs are stiff, so each RK4 stage folds them into the mass matrix through each
  contact point's Jacobian (`Jᵀ(h·C + h²·K)J`): contact stays stable even at one step per
  frame, where the explicit version blew up.
- **Static friction**: a corner that touches the floor is anchored there and pulled back by
  a stiff spring; only when that pull passes μ times the load does the anchor slide along
  (Coulomb friction). Friction as a damper alone, as it was, lets any steady sideways force
  creep a foot along: a person standing still slid 8 cm a second, and one stopped mid-stride
  did the splits.
- **Contact with world bodies** (`Robot::touch`): link corners inside a body, and box
  corners inside a link, are pushed apart by the same kind of spring, and the body gets the
  opposite impulse, so momentum passes both ways.
- **A moving base** is massless slide joints (x, y, and for the walker z) and the pitch
  hinge ahead of the body, so the hopper moves in a plane and the walker can also be shoved
  sideways.

Not there yet: tipping out of the plane (the walker can slide sideways but not fall
sideways), sensors, and loading models from a file.

## Reinforcement-learning interface

`src/env.rs` wraps the robots in the usual contract:

```rust
let mut env = Env::new(Task::Balance);       // or Task::Hop, Task::Reach, Task::Imitate
let mut obs = env.reset(seed);               // same seed, same start
loop {
    let step = env.step(&action);            // one number in [-1, 1] per motor
    // step.obs, step.reward, step.terminated (failed), step.truncated (10 s limit)
}
```

`Learner` is a small hill-climbing trainer over a linear policy. It learns to
balance the cart-pole in a few dozen episodes; the "Learning to balance" scene
runs it live. `tests/env.rs` checks sizes, seeding, termination, the time limit,
bad actions, and that learning succeeds for five seeds.

### From Python

`python/physics_simulator.py` calls the Rust library through its C interface
(`src/capi.rs`) using only the standard library:

```sh
cargo build --release
PYTHONPATH=python python3 -c "
from physics_simulator import Env
env = Env('hop')                      # or 'balance', 'reach'
obs = env.reset(seed=1)
obs, reward, terminated, truncated = env.step([0.0, 0.0])
"
python3 -m unittest discover python   # tests
```

With `gymnasium` and `numpy` installed, `GymEnv('hop')` is a standard
`gymnasium.Env` and passes Gymnasium's environment checker, so it can be handed
to RL libraries that accept Gymnasium environments.

### Training the hopper and watching the result

`python/train_hopper.py` trains PPO (Stable-Baselines3) on a task, keeps the best
checkpoint as `ppo_<task>.zip` and writes its network to `ppo_<task>.bin`:

```sh
pip install stable-baselines3
python3 python/train_hopper.py hop 1000000 0      # task, steps, seed; about 15 minutes on 4 cores
cp ppo_hop.bin src/hop_policy.bin                 # then rebuild web/sim.wasm as above
```

`src/hop_policy.bin` is compiled into the library. `env::hop_policy` runs the
network and the "Trained hopper" scene plays it back, one 10 s run after another.
`tests/env.rs` checks that the committed policy completes the full 10 s from 100
different starts.

The committed policy (seed 0) covers about 44 m in 10 s (4.4 m/s) at 2.4 hops per
second. Seeds 1 to 3 also learn to hop, at 46 to 50 m in 10 s. Seed 2's policy falls
on 1 of the 100 test starts, which the 10 evaluation episodes during training did
not show, so run the test before trusting a new policy.

The same training with and without the limit, seeds 0 to 3, each policy run
from 100 starts:

| | Peak leg speed | Peak leg power | Median speed | Runs that fell |
|---|---|---|---|---|
| No limit | 21 to 31 m/s | 8.7 to 13.9 kW | 4.1 to 5.6 m/s | 37 of 400 |
| Limit | 5.0 to 5.1 m/s | 560 W | 4.4 to 5.0 m/s | 1 of 400 |

Without the limit every seed drove the leg at speeds and powers no 11.5 kg robot
could reach. The limit barely changes how fast the hopper travels, because that
depends more on leg force than on motor power. The limited policies also fall
far less often, perhaps because a motor that weakens as it speeds up gives
smoother, more repeatable hops.

## Walking person

`robot::walker` is a 70 kg planar body: torso, thigh, shin and foot per leg, and an upper
arm and forearm per side, with motors about as strong as human muscle. It walks by
**imitating motion capture**, the DeepMimic approach (Peng et al., 2018) in miniature:

1. **Recorded walks at three speeds.** `python/mocap.py` reads subject 07 of the [CMU
   Graphics Lab Motion Capture Database](http://mocap.cs.cmu.edu/) (which may be copied and
   redistributed without permission) walking slowly (trial 4, 0.93 m/s), normally (trial
   1, 1.36 m/s) and briskly (trial 12, 1.93 m/s). Forward kinematics gives every joint's 3D
   position; each limb is projected onto the side-on plane the walker moves in; one stride
   is cut out at the heel strikes and its left and right halves averaged into one step. The
   result is `src/mocap_walk.rs`: torso, hip, knee, ankle, shoulder and elbow angles for the
   stance and swing sides through one step of each walk.
2. **A tracking controller** (`robot::imitate`) aims every joint at the recorded angle for
   the pace it is asked for (`Robot::command`), blending between the two walks either side
   of it, with SIMBICON's balance rules on top (Yin, Loken and van de Panne, 2007): the
   stance hip holds the torso upright, and the swing foot lands further ahead the further
   and faster the body is ahead of the stance foot. Alone it cannot walk: joint springs pull
   only once a joint is already off target, so they trail the recording.
3. **A learned correction** (`robot::mimic_walk`): a network of two 64-unit layers adds up
   to ±0.3 rad to six of those targets (torso, swing hip, knee and ankle, stance knee and
   ankle). PPO trained it on `env::Task::Imitate`, rewarded equally for matching the
   recorded pose and the pace asked for. Each episode starts at a random point in the
   stride, or standing still, feet together or stopped mid-stride; about every three
   seconds the pace asked for changes (0.6 to 1.6 m/s, or a quarter of the time, stop);
   and about every two seconds the chest is shoved with up to 300 N. It sees and acts in
   stance/swing terms, so one network drives both legs.
4. **Standing still** is a separate, hand-written controller (`robot::stand`), as in most
   game characters and robots. Asked to stop, the walker keeps stepping until a footfall
   lands past the capture point (the centre of mass plus speed·√(leg/g), where a step must
   land for the body to come to rest), then holds its pose there, knees straight and feet
   flat; feet together, the ankles keep the centre of mass over the middle of the feet.
   Asked to go, it steps off with the rear foot. Because the stop happens inside the
   controller the policy trained with, the policy learned to arrive at a footfall the
   standing controller can hold; with a stop bolted on afterwards, it fell.

Measured over seconds 5 to 15 (normal pace unless stated):

| | Hand-tuned SIMBICON | One walk (before) | Three walks, pace control |
|---|---|---|---|
| Joint angles off the recording (rms) | 14.6° | 6.8° | 7.0° |
| Speed, cadence, step | 1.14 m/s, 1.9/s, 0.6 m | 1.18 m/s, 1.9/s, 0.61 m | 1.28 m/s, 1.8/s, 0.71 m |
| Asked 0.8 / 1.36 / 1.6 m/s, walks | | | 0.73 / 1.28 / 1.46 m/s |
| Stops and stands, then walks on | | | yes |
| 250 N shoves survived, both ways through a stride | 36 of 36 | 36 of 36 | 36 of 36 |

**Seeds.** Training is not deterministic in outcome, so three seeds were trained (2.5M steps
each, about 100 minutes with all three sharing 4 cores) and each checked against the whole
test suite: seed 0 passes every test and is the one committed; seed 1 fails one (its swing
knee peaks at 49°, the test asks for 50° or more); seed 2 fails two (8.9° off the recording
against 8°, and it falls while stopping). Before stops were part of training, all three fell
or failed to come to rest when stopping.

**Uneven ground.** The floor is a side profile, `Robot::terrain`: points joined by straight
lines (slopes, ramps; a step is two points a hair apart). A link corner below it is pushed
out to the nearest point of the profile, so off a slope square to the surface and off a
step's face sideways (a toe catches on a step rather than being lifted onto it); friction,
static friction's anchors included, works in the surface's own plane.

The policy sees the floor's height 0.2, 0.4, 0.6 and 0.8 m ahead of its hips
(`robot::terrain_ahead`), and half its training episodes run on random courses
(`env::course`) of slopes and steps up to 15% and 15 cm. Each case below starts the step or
slope at four points of the stride (where a foot lands decides a lot):

| | trained on flat ground, blind | sees ahead, trained on courses | + captured step up |
|---|---|---|---|
| steps up 8, 10, 12, 15 cm | 4 of 16 | 10 of 16 | 16 of 16 |
| steps down 8, 10, 12, 15 cm | 12 of 16 | 13 of 16 | 13 of 16 |
| uphill 12, 15, 20% | 11 of 12 | 11 of 12 | 12 of 12 |
| downhill 12, 15, 20% | 2 of 12 | 12 of 12 | 12 of 12 |

`walker_takes_kerbs_and_steep_slopes` holds it to most of this. It walks random courses of
8% slopes and 5 cm steps (the blind policy did too), and the crossing's pavement meets the
road in dropped kerbs.

A 15 cm kerb used to trip it, and not for want of reach. Its corrections to the swing hip and
knee were often pushing against their 0.3 rad limit, so they were given 0.5 rad and it was
retrained on courses with steps up to 20 cm: steps of 8 to 12 cm up went from 9 to 11 of 12,
but steps down and stopping broke, and 15 cm fell from 1 of 4 to none. Watching it fail
showed why: its foot often lands just short of the kerb, and the next swing, which lifts the
toe to 15 cm only in mid-swing, as the captured walk does, reaches the edge still 3 to 11 cm
up and catches the kerb's face. A person takes a kerb with a different movement, the knee
lifted high before the foot goes forward.

So it now has that movement, captured: CMU subject 83 walking up a few stairs (trials 27-29),
the first step that lands a level up in each (12-13.5 cm), averaged into one step
(`mocap_step_up`, written by `python/mocap.py --step-up`). Its swing hip comes up to 0.83 rad
and its knee folds to 1.48 rad, against 0.6 and 1.1 walking. When the floor between the swing
foot and where it will land rises above the floor it left (`robot::step_up_ahead`, looking a
long stride ahead so the step is seen in time), the swing leg's targets are blended toward
that step, in proportion to the rise, at half strength: in full, on top of the policy's own
lifting, small steps fared worse. The same rule lifts the trailing foot, which has to clear
the kerb's edge too. Over eight starting points of the stride, steps up of 15 cm went from 2
to 8 of 8, and of 18 and 20 cm, which it never managed, to 6 of 8; steps down did not change,
and uphill slopes, where the floor ahead rises too, went to 12 of 12. No retraining: the
policy still corrects as before, on top.

It lands heel first, steps evenly, and once knocked down goes limp, then gets up (below).
To retrain: `python3 python/train_hopper.py imitate 2500000 0`, which starts from the
committed policy (`warm_start`: its weights, zeros for any new inputs), then try each
`ppo_imitate_<steps>.bin` it writes in place of `src/walk_policy.bin` with
`cargo test --release`, and keep one that passes everything; trust the tests, not the
training log. The committed one took two runs (2M steps with 60% of episodes on courses,
then 1.25M more at half, after which it walked closer to the capture on flat ground) and was
the only one of the second run's checkpoints to pass every test: by return, the best
checkpoints walked 9.4° off the capture, or fell while stopping.

The controller asks the policy for its corrections on every substep (960 Hz), though it
chose them once a frame (60 Hz) in training. Asked once a frame instead, as in training,
this policy failed two tests (8° off the capture; 7 of 12 steps up, not 9): querying it more
often gives it fresher feedback, and its corrections vary smoothly with the state. (The
checkpoint was picked by testing it at 960 Hz, which favours that rate; the get-up policy,
below, is the opposite case.) Limits: it walks in a plane (no hip sway or pelvis twist) and cannot
turn; the brisk end is capped at 1.6 m/s (asked for the captured brisk walk's 1.9 m/s, it
fell within a second); it walks about 5 to 10% slower than asked; and standing still, it
withstands a nudge (about 120 N) but a hard shove topples it, where a person would step.

In the browser the links are drawn as a person (tapered limbs, head, hands, shoes,
clothes); the physics underneath is the same set of boxes.

### Getting up

Knocked down, the walker goes limp until it comes to rest, as people do, then a second
learned policy (`env::Task::GetUp`, `src/getup_policy.bin`) gets it up. It sets target
angles for the hips, knees, ankles, shoulders and elbows, which stiff joint springs follow.
It practised from 24 falls (`robot::fallen_poses`: the walker shoved forward or back at
different strengths and moments, then left to come to rest), with a reward for hip height
times uprightness, plus one for each step standing on both feet. That last part paid it to
stay up, so it also does the standing afterwards. Asked to walk, it hands over to the
walking controller, which settles the legs straight and steps off.

`getup_policy_stands_from_most_falls` checks that it is standing 10 s after 23 of the 24
falls. `knocked_down_walker_gets_up_and_walks_on` knocks it over mid-walk four ways, the
harder shoves throwing it off its feet, and asks that at least three get up and walk on;
all four do, up within 5 to 16 s. A get-up that has not stood for 15 s goes limp and starts
again.

Training it (`python3 python/train_hopper.py getup 4000000 0`, about 2 hours on 2 CPU
threads) taught a lesson. The training log ended at a return of 675, well short of the
~1100 a perfect run would score, which looked like a policy half done. In the simulator it
stood up from 23 of 24 falls. The return was low because it takes 1 to 4 s to get up and
earns little while lying down. And the first in-game tests failed for a reason that had
nothing to do with the policy: the controller runs on every one of the 16 substeps per
frame, so the policy was being asked for new targets 960 times a second, where in training
it chose once a frame. Asked only at the start of each frame, it went from 5 of 24 to 23 of
24. Its targets are held poses, which re-asking every substep made jitter; the walking
policy's corrections are not, and it walks better asked every substep (above).

It gets up its own way, not a person's: from a fall onto its back it usually rolls over
backwards, legs over its head (in 20 of the 24 falls a foot passes 30 cm above the hips),
and some falls end with it shuffling on its seat before it rises. Getting it to rise as
people do was tried and did not work, at the training this machine can do (about a million
steps an hour; DeepMimic-style skills take tens to hundreds of millions):

| fine-tuned from the committed policy, with | stands up | rolls over |
|---|---|---|
| (committed policy) | 23 of 24 | 20 of 24 |
| a style reward: the nearest of a person's captured get-up poses (CMU subject 140) | 22 | 18 |
| that, and a cost for rolling over | 22 | 18 |
| that, and half the episodes starting partway through a captured get-up | 20 | 16 |

The penalty and the style reward can say what not to do, but the policy only knows one
way up from its back, and a person's way (sit up forwards, feet in, push up) is too far
from it for small random changes to find. Starting from captured poses (DeepMimic's
reference state initialisation) is the right tool but needs far longer training than was
done. The captured get-ups also needed cleaning first: lying down hides the markers, and a
third of the frames had a knee or foot through the floor or a leg splayed sideways, which
seen side-on is a stub at a meaningless angle. The code is in the history (commit `5fe3dca`:
`mocap.py --getup`, `robot::getup_style`, `pose_as_captured`); it was taken out because,
without much more training, it makes a worse policy than the reward above. Limits: it
practised only falls forward or back, in the plane, and may take two attempts.

### Walking in 3D

`src/walker3d.rs`. The same body with the plane taken away: 22 joints, the torso free to
roll and turn, hips that also swing out and twist, ankles that also roll.

Forward, it walks exactly as the planar walker does: `drive3d` copies this body's
forward-plane joints onto a planar stand-in (`Robot::shadow`), runs the motion-capture
controller on it, and applies the torques it asks for. Sideways, it uses SIMBICON's rule
(Yin, Loken and van de Panne, 2007) turned through a right angle: the swing foot lands
further out the further and faster the body is tipping that way, the stance hip holds the
torso level and facing ahead, and each foot rolls to lie flat. A policy trained in 3D
(`env::Task::Walk3d`, `src/walk3d_policy.bin`) corrects both: the planar policy's six
corrections, plus where the swing foot lands sideways and which way the body faces.

Getting there took two findings:

- **The stance leg is not always on the ground.** A captured step begins as the swinging
  foot slows for the floor, a moment before it lands. In the plane that only shifts when the
  stance hip holds the torso, but here it chose the leg to hold the body's roll and heading
  against the ground, and for the first ~15% of every step that leg was in the air: the body
  spun about the vertical within half a second. It now takes the leg actually bearing weight
  (`support`). Four other fixes (sideways gains, stiffer heading, exact foot contact, arm
  swing) were tried first and did not help.
- **Not a 3D problem.** Without the policy's corrections the 3D walker fell within half a
  second, but so does the planar one. So it was trained, starting from the planar policy
  (`warm_start` in `python/train_hopper.py`: its weights for the inputs the two share, zeros
  for the new ones) and shoved forward, back and sideways.

`walker_in_3d_walks_and_catches_itself_sideways` walks it 12 s and shoves it sideways
(about 120 and 200 N for 0.2 s) at four moments of the stride:

| | 3D SIMBICON (hand-written) | first trained policy | now |
|---|---|---|---|
| walked in 12 s | 10.7 m | 14.1 m | 16.6 m |
| drifted sideways | 1.3 m | 0.9 m | 0.11 m |
| sideways shoves survived | 12 of 16 | 12 of 16 | 15 of 16 |

Walking straight took a third finding. Trained longer, the first policy got faster and
drifted more (2.7 m by 3M steps): it slid sideways at a steady 0.23 m/s against its own
heading, which its reward, a weak term for sideways speed, let it trade for pace. A reward
for keeping to the line it set off on made things worse at first (3.1 m), because the policy
could not see that line: nothing in its observation said how far it was off it, so the
penalty was noise to it. Given that offset as one more input (`walk3d_obs`), it held the
line within 600k steps (0.03 m in 12 s, 13 of 16 shoves); the committed policy trained on to
2.7M, trading 8 cm more drift for two more shoves survived. A policy can only learn to
control what it can observe.

It turns. Its course is a heading and a line rather than the x axis (`walker3d::steer`): the
stand-in, the sideways rule and the policy all work in a frame turned to the heading, and a
new heading starts a new line where it is, so a turn does not count as straying. The policy
never practised turning, yet `walker_in_3d_turns` turns it 90 degrees left, 90 right and right
round, ending within 0.1 rad of the new heading and 0.2 m of the new line. It turns at about
30 degrees a second (in the page, the arrow keys), as a person walking does: a planted foot
lets the body twist only as far as the hip turns, 0.6 rad, in a 0.6 s step, so faster turns
ask the impossible. (Trained on turns at up to 90 degrees a second, the policy only got worse.)

It steps off from standing, as people do: weight onto one foot first, then the step.
`walker_in_3d_steps_off_from_standing` stands it 2 s, feet together, then asks it to walk: it
stands on one leg for a moment and walks 11 m in 10 s (and as well facing other ways, asked
to walk at once, slower, or after standing 5 s). Before, it never took a step: the stand-in
restarts walking at a heel strike, the rear leg pushing off, which in the plane is a small
shuffle, but here that foot still bears half the weight and pushing it back only kicked the
other leg forward off the floor. Standing on one leg (`walker3d::lift_off`, `balance`) took
three findings, each found by tracing a fall:

- **Two feet down is an unstable linkage.** With both feet planted the legs and pelvis are a
  parallelogram, which gravity tips further the further it leans (about m·g per metre:
  70 N·m at a 10 cm shift). The hips' slide only just beat that, so the weight arrived over
  the foot at 0.3-0.4 m/s and carried on past it. Cancelling gravity's push and capping the
  rest, it now slides over at a steady 0.1 m/s, 60% of the way while both hips can push.
- **A foot coming off the floor has nothing to push on.** Any hip torque meant to shift the
  body, put through a leg that is losing its load, just swings that leg; twice the
  lifted leg swung in under the body and planted itself on the far side. Once lifting starts
  its hip only holds it hanging.
- **A foot is 9 cm wide.** On one foot, ankle torque over body weight is how far the centre of
  pressure sits from the ankle, so the ankle's roll can push back by at most about 30 N·m
  before the foot tips onto its edge. A stiff joint target asked for far more, and the
  foot skated. The ankle now sets the centre of pressure directly, capped inside the foot.

Two more were needed to walk on from there: the policy's corrections are left out of standing
(it never learned to stand, and its corrections pushed the standing walker backward), and the
lift has to be quick, thigh up as well as knee bent, or the stance knee sags and the foot
never clears.

Limits: asked to stop, it stands in only about a quarter of stops (see Stopping); those it
does, it walks on from. It gets up from lying any way up, kneeling or a crouch.

**Stopping.** Asked to stop at 0.7 to 1.0 m/s, it stops at a footfall, its feet a stride
apart, and takes a closing step (`walker3d::close`): it brakes onto the front foot, then
lifts the rear one and brings it up beside it. Of 48 stops (twelve points in the stride at
each pace) it stands 5 s, still, both feet flat, after 13: 7, 3, 3 and 0 of 12 at 0.7, 0.8,
0.9 and 1.0 m/s; of 48 others it was not tuned on, 10
(`the_3d_walker_stops_and_stands_still`). Every stop that holds walks on again when asked, as
from standing (`the_3d_walker_walks_on_after_stopping`; 4 of 4 tried). Feet side by side it
stands, as it rises (below), on two feet as one support
(`walker3d::share`), the way a humanoid robot balances: the floor's push on the body is put
where it drives the capture point (where the body would come to rest, `com + v/ω`) back to
the middle of the feet, anywhere in the outline of both soles, by sharing the weight between
them, and each foot's share (a force at a point on its sole) becomes its leg's joint torques
through the leg's Jacobian. Braking, that point is driven not to the middle but along the line
between the soles to the front one (the body only stays over the two soles' outline that
way), and once the forward motion is braked the body stands on the front foot (`balance`)
while the rear one is lifted, its thigh set by solving the leg's reach for the foot to land
beside the other, the knee straightening as the gap closes.

- It does not do better because of where it stops. At the footfall the planar walker stops
  on, the weight is still over the rear foot (8-13 cm aside of the front one) and the
  capture point already past the front toe, so braking wants the centre of pressure at the
  front toe and moving the weight across wants it toward the rear foot, behind. At 1.0 m/s
  the feet land 57 cm apart and 34 cm aside. It cannot slow down first: asked to walk at
  0.4 to 0.6 m/s it falls before stopping.
- The share's push barely moved the weight sideways. Taken from the floor's springs under
  each corner, the centre of pressure stayed 3-6 cm inside the front foot while the share
  asked for it to move 4.5 cm toward the rear one: the legs and floor are a closed loop, and
  how the weight splits between the feet is set by what the joints squeeze against each
  other (here the hips holding the torso upright), not by each leg's own push. The hips
  sliding the pelvis over instead, as for stepping off, took it from 8 to 13 of 48.
- Waiting until it is over the front foot sideways before lifting the rear one did worse
  (8): the rear foot, lifted as soon as the forward motion is braked, lands where the body
  drifts, as in walking.
- An evolution search over its 15 numbers found 21 of the 48 but 8 of 48 others: fitted to
  those stops, not better, and not used.
- Closing that loop did not help either. Measuring the centre of pressure from how deep each
  sole's corners sink and asking the share for the target plus the miss halved the miss (9 cm
  to 4-5), but stood 14 of 48 (14 at twice the gain): in the stops that fall the capture point
  leaves the soles' outline within 0.3 s, to 35 cm outside by the fall, past where any push
  from inside it can bring it back. Not used.
- Nor retraining the walking policy with the feet's limits, from the shipped one, so it might
  arrive at the stop slower: by 0.32M steps its return had not regained its start (146 for
  182) and it stood 12 then 5 of 48, some falling before they stopped.

Before the feet had limits:

- It stood after 42 of 48 stops, each on a foot turned over (ankle past -1.2 rad or the
  foot's roll past 1 rad, mostly upside down): the shared push through the ankle, meant for
  a flat sole, rolled a foot that was on its toes or edge on over, and a foot spinning free
  passes no torque. With ankle limits (-1.2 to 2.2) and the feet's roll within ±0.8 it
  stood in 3; the share now turns a foot tipped past 0.25 rad back flat instead of pushing
  through it (12). Holding the feet flat with no push through the ankles, none.
- Two details mattered. Holding the hip at the height it stopped at, not straightening the
  knees on top of supporting the weight, which bounced both feet off the floor. And how hard
  the capture point is pulled back: pushing from half its distance beyond it, not its full
  distance (37 of 48). Commanding the push up to a centimetre past the soles' edges gained at
  most one more.
- Waiting to stop until the capture point is inside the soles' outline (some of the stops
  that fail begin with it 6 to 40 cm outside) made no difference with 5 cm to spare (42 or
  43 of 48, as without) and was worse with none (37): the walk carrying on with no speed
  asked is no safer than the stop.
- The 6 that fall: in each, a foot rolls up onto its toes (the rear one pushing off, as in
  walking, or the front one before it is flat), and the body is driven on. A spring holding
  the feet flat made it worse either way round (in an earlier version, 5 and 0 of 24 where
  it stood 14).
- Walking on from where it stopped failed: 0 of 8, falling within 1-2 s. Its step-off from
  standing is the one for feet together, and its feet were a stride apart, one turned over.

Before this, what was tried, with each foot leaning on its own ankle: asked to stop it fell
within two seconds. It stops at the footfall the planar walker would stop on,
which at its slowest pace lands 36 cm out to the side (catching 0.4 m/s of sway) and 58 cm
ahead of the other, the body still moving 0.6 m/s: the centre of mass is then 12-23 cm from
either foot, far past the 4.5 cm a foot can push back over, so there is no foot to make a
closing step from, and standing on both, the trailing leg is dragged off the floor as the body
carries on. What was tried:

- Training on stops, a quarter of its episodes starting from standing, with a closing step
  on one leg available once stopped: it stood 2.0 s after stopping at 0.3M steps, then 1.3 s
  and 0.9 s, walking and turning worse each time. (Earlier runs started 62.5% of episodes
  standing, through a misread of `Rng::uniform`'s range, since fixed; they did no better.)
- Placing the last step by hand at the capture point, forward and sideways, from 0.3 to 1.2
  m/s, then stopping as it lands: it fell within 0.4 to 1.1 s every way. The aimed step lands
  short, or wide of a capture point that moves through the step, and the walking policy,
  which corrects every step, never practised such a step.

- Making the slow walk itself sound first. Held at 0.6 m/s, the slowest it walks before
  stopping, the shipped policy drifted sideways (1.1 m in 3 s) and fell within 8 s: it had
  hardly practised walking slowly, as its training's new paces came from the same random
  draw as the choice to stop and so were never below 0.85 m/s (now fixed: half are below 0.9).
  A step there lasts about 0.7 s, long enough for the sideways tip to grow tenfold. Making
  the stance ankle push back against sideways speed (up to 3 cm of the foot), as on one leg,
  looked like a cure in one run (14 s held at 0.6 m/s, not 7.5) but was luck: slow walking
  here is chaotic, a rounding difference turning 14 s into 3 s, and over eight starts it
  fell as soon without (median 4 s) and held 0.8 m/s less often (6 of 8, not 8), so it was
  taken out. Slow-walk changes are now judged over eight starts. Foot placement at the
  capture point instead of SIMBICON's rule made it worse, the policy having learned against
  the old rule. Retrained on slow paces and stops, for up to 1.2M steps: it still fell at
  0.6 m/s within 5-7 s, and stood under 1.3 s after stopping.

- Looking for a place to stop at all. The planar rule stops once the capture point is
  behind the front toe, which is all a body in the plane needs; in 3D it must also be inside
  the outline of both feet. Walking at 0.7, 0.8 and 0.9 m/s, it is inside only for the first
  1 to 3 frames after each footfall, by 1-5 cm, and outside, by up to 20 cm, for the rest of
  each double support: the walk never offers a stance it can stop in, as walking needs the
  weight to be on its way across. At the moment it stops, the centre of mass is still over
  the rear foot sideways and nearly over the front one forward.
- So a stopping step, landing under the sideways capture point instead of out past it (as a
  walking step must, to turn the sway back), re-aimed every substep. In one run it came to rest
  over the front foot, and fell later. Over 24 stops (0.7, 0.8, 0.9 m/s, from eight points in
  the stride) it stood 5 s in none with `stand`; none with each ankle's torque capped where
  the centre of pressure reaches the sole's edge (beyond, the foot tips onto its toes, which
  `stand` did) and the torso held upright with the feet apart; and 1 with the rear foot then
  stepping in beside the front one (on one foot the body drifted outward). The old stop: none
  (falling 0.6-2 s after stopping).

Each change moved the numbers a little and none past falling. What it lacked was balance on
two staggered feet as such: placing the centre of pressure anywhere in their outline by
sharing the weight between them, rather than each ankle leaning on its own. That is
`walker3d::share`, above.

**Getting up.** `env::Task::GetUp3d` is the planar get-up turned 3D: a target for each of its
16 motors, from 24 falls made by shoving it every way while walking. Its falls end any way up
(6 face up, 9 face down, 9 on a side), so it sees which way is up in the torso's own frame.
Two findings:

- The root's yaw, roll and pitch hinges lock at roll ±90°, lying right on its side, where
  the motion equations break down: random flailing blew the simulation up 2 times in 300,
  and training crashed twice. Any chain of three hinges locks somewhere, so the root now
  switches between two (`walker3d::keep_clear_of_lock`): yaw, roll, pitch as it walks, which
  locks lying on a side, and yaw, pitch, roll, which locks lying face up or down. No pose is
  near both, so once the middle hinge passes 1.2 rad it is re-expressed in the other chain
  (`walker3d::set_chart`): the same pose and motion, the hinges turned the other way round.
  Falls right onto a side now come to rest with every number finite
  (`the_3d_walker_falls_onto_its_side_without_the_numbers_breaking`), the falls it practises
  from include them (12 of 24), and random flailing hit the safety net once in 300 episodes.
- Trained 4.4M steps (about 3.5 hours here), it gets up partway in most falls and meets the
  standing test in up to 11 of 24, but stays up in none: it arrives still sliding at 0.7-1.1
  m/s. Handing over to `stand` once up does not catch it either. Paying more for being still
  once up did not help in 0.8M steps; in a third of the falls it never gets up at all.
- Paid for stillness at any height, it learned to lie still in 18 of 24 falls (5.0M steps):
  lying still paid more than a risky attempt. Paid for it only nearly up, and starting a
  quarter of its episodes crouched and a quarter standing but jostled, to practise the last
  part, it still lay still in about half the falls at 5.0M steps, got up partway in the rest,
  and stood up from none; started standing, it did not stay standing either.

The planar get-up took 4M steps for a simpler problem (10 motors, in the plane). Balancing
16 motors in 3D, from any way up, is a much larger search for this machine's training (about
a million steps an hour), so two further pieces were built:

- **A captured get-up to imitate.** `python/mocap.py --getup3d` retargets six get-ups from
  CMU subject 140 (face down, on a side, on the back, two each) to the 3D walker's joints
  (`walker3d::getup_clips`, each ending standing), and `env::Task::GetUp3dMimic` imitates them
  the DeepMimic way: episodes start at random points of a random capture, the policy sees the
  pose 0.1 s ahead and is paid for matching the joints, the torso's tilt and the hips'
  height, and an episode ends once the hips drop 35 cm below the capture's. Trained 2M steps,
  started at the beginning of each capture it follows 35-61% of it and stands in none: it
  fails where the person pushes up off the floor onto their feet.
- **Rising from a crouch or kneeling** (`walker3d::begin_rise`). Driving the joints smoothly
  to standing rises to full height and then topples backward: the knees straightening push
  the hips back behind the feet. It rises under the stopping balance (`share`, see Stopping
  above): the hips' height target eased from where they are to 0.9 m over 2.5 s, both feet
  sharing the weight with the centre of pressure kept under the capture point, then handed
  to the walker's standing with that height target kept, so the stance does not sag at the
  handover. Each hip's sideways swing and twist are held straight while it rises: folded
  deep, a leg carries little weight and its share's torques swung it inward and rolled the
  foot onto its side. It stands from every crouch 0.4 to 0.8 deep, facing any way
  (`the_3d_walker_rises_from_a_crouch_and_stands`), and from kneeling: on one knee with the
  other foot forward flat, and on both knees with the feet tucked under, shins level
  (`the_3d_walker_rises_from_kneeling`). Sitting back on tucked feet bends each ankle far
  further than a person's can; it works here only because the body's ankles have no limits.
  While a shin still lies along the floor, its knee is held folded and its ankle stands the
  shin up, and the share takes over as the shin rises (fully at 20° up), or as soon as the
  other shin is steep (37°), since a foot is then under the body; the feet's roll is left
  free only while both shins are low. A crouch's shins are steeper, so it never comes in
  there. The share alone pushes as if the weight were on the sole, 40 cm behind the knee,
  which only straightens the knee: with the knee on the floor that shoves the hips forward
  onto the face. From the kneels the crawl below arrives at, the share alone stood 8 of 95.
  Gating both legs on the steeper shin alone let the lagging leg's knee straighten (86 of
  96 got up from lying, against 90), and gating each on its own shin alone failed on one
  knee, its feet rolling over.
  In a grid of 96 crouches, also with feet staggered, the pelvis tilted or the deepest squat
  leaning far forward, 92 stood (the earlier rise, `stand`'s balance with the knees
  straightened on a schedule, 61). The rise's length matters: 1.5 s stood 72, 2 s 77, 2.5 s
  81 before the hip springs, 3 s 76, 4 s 68. It also needs the walker's usual 16 physics
  steps a frame; at 8 it falls.

Together: started 70% of the way through each capture, already crouching, the imitation
policy hands over to the rise within a few frames and 4 of the 6 stand (measured with the
earlier rise, not re-run). From the floor, none: the policy never gets both feet down with
the torso upright. Why following the captures from the floor is hard:

- The captures, where the imitation fails (about 40% through), pop from kneeling, shins on
  the floor and feet behind, to a squat in 0.3 s. That is no slip of the policy: this body
  has no still way from hands to feet: in the deepest squat that keeps the weight over flat
  feet, its hands (the wrist end of the forearm) stay 27 cm off the floor. Not only the hip
  is to blame (it bends at most 1.8 rad, 103°; people about 120°). Searched over every such
  squat, the hip let bend to a person's 2.1 rad still leaves the wrists 20 cm up, and with a
  12 cm palm added, 8 cm; only with the knee also folding to a person's 2.6 rad (here 2.4)
  does the gap close to 3.5 cm. The body was tried with the 2.1 rad hip: walking, stopping
  and kneeling unchanged, rising from crouches worse (88 of 96 against 92), so it was left at
  1.8. Moving the weight from hands to feet has to be a throw. Trained another 0.5M steps,
  the imitation's return fell (272 to 181).
- The planar get-up (`env::Task::GetUp`, up from 23 of 24 falls) driving the 3D body's
  forward-plane joints, as the planar walk drives the 3D walk, the sideways joints held
  straight: up from none of the 24 3D falls. It gets up by rolling over its head (the feet
  0.5-0.8 m above the hips), which the plane holds upright and 3D tips over sideways.

- **Getting up from lying face down** (`walker3d::begin_get_up`). So it goes by way of
  kneeling: lie flat (1 s), hands under the shoulders, push up onto hands and knees, sit back
  onto the heels, kneel upright on the feet tucked under, hold the kneel 1 s, then rise
  (above). Every joint is eased between keyframes, the hips also holding the torso's pitch
  and keeping it level. Written by hand, 8 of 24 noisy face-down starts (joints off by up to
  0.1 rad, facing four ways) reached a still kneel, most falling back onto the face as they
  sat back; an evolution search over the keyframes, their timing and the gains, scored on
  those 24, found 24 within 4 generations, and on 96 starts it had not seen, 95 knelt. Each
  foot's roll is held flat while crawling and let go as it sits back: kneeling, the feet lie
  along the shins and the knees and feet close a loop through the floor, and a foot held at
  an angle fought it, rocking the body by up to 0.4 rad and sliding it about. From lying flat
  facing any way it stands up within 30 s (`the_3d_walker_gets_up_from_lying_face_down`),
  and from 95 of 96 noisy starts (92 within 16 s). Of the 24 recorded falls it stands from 13: 7 of the 9 that ended face
  down, and some on a side, which lying flat rolls onto the front. Without first lying flat,
  4 of 24: the keyframes were found from lying straight.
- **Rolling over** (`walker3d::begin_get_up`, not face down). Lying on its back or a side, it
  first rolls onto its front: three keyframes for every joint, both legs' sideways swing and
  twist included, then easing straight. Its arms only swing forward and back, so they cannot
  reach across; the roll comes from the legs and from an arm pressing into the floor. Found
  by the same search over 16 noisy face-up starts (none rolled over at first, all 16 after
  29 generations; of 48 it had not seen, 45 rolled over). The root's hinges are switched
  clear of their lock as it passes over its side. A roll that leaves it not face down, or a
  crawl that ends anywhere but kneeling upright, starts the get-up again. Within 30 s it
  stands from lying face up facing any way and from 47 of 48 noisy face-up starts
  (`the_3d_walker_gets_up_from_lying_on_its_back`), and from 22 of the 24 recorded falls,
  any way up, with no simulation blow-ups.

What is left: stopping from walking pace (above), and rising from a kneel that is not still.
Started in kneels with each joint off a little and moving (up to 0.5 rad/s turning), 17 of
24 stand (11 before the feet had limits). Those that did not, before, never left the floor: their hips drift forward off the heels onto the
knees, which the ankles then cannot lift, and the hand-over to walking, at hip height 0.45,
throws them over; those that stand sit back over their heels. In 1 of the 24 the simulation
used to blow up. Risen, it balances under `drive3d`, which, knocked over, kept driving as if
upright, so nothing kept the root clear of its lock; it now goes limp, as when walking
(`the_3d_walker_knocked_over_while_standing_goes_limp`).

## Car

`src/vehicle.rs` is a raycast vehicle, the usual game-engine design: a rigid body in
the `World` carried by four spring-damper suspensions, with tyre forces from Pacejka's Magic
Formula capped by the friction circle. Front-wheel drive through an open differential from
an engine with a torque curve (175 N·m at 4500 rpm, about 90 kW) and a five-speed automatic
gearbox with a rev limiter; front-biased brakes with ABS; Ackermann steering; anti-roll bars;
aero drag and rolling resistance. Each wheel's spin is stepped implicitly, since the tyre
makes it stiff.

- **Wheels are shape casts.** Each wheel sweeps a tyre-sized sphere down from its mount
  (`sphere_cast`: a ray against every shape grown by the tyre's radius, so boxes get rounded
  edges) and pushes back on whatever it finds: ground, kerb, ramp, crate, log. Meeting a kerb,
  the tyre touches its corner ahead of its lowest point and rolls up over it, rising about
  1 cm per cm of travel at first; the single ray it replaced found the kerb all at once and
  jolted the wheel up 10 cm in one step.
- **The gearbox shifts like an automatic**: its shift points follow the throttle (gently it
  changes up from 2000 rpm, flat out near the red line; off the throttle it changes down near
  idle), judged by road speed from the undriven wheels so wheelspin is not taken for revs.
  With fixed shift points it waited for 6200 rpm whatever the throttle, so the autopilot
  cruised at 50 km/h in first gear.

`tests/vehicle.rs` checks it against textbook numbers: 100-0 km/h in 39.0 m against the
ideal v²/2μg = 39.3 m, 0-100 km/h in 9.2 s with clean upshifts (about right for 90 kW; a
Civic 1.5T has about 130 kW and does 7 s), sideways acceleration v²/r on its circle with
under 4° of body roll, a wheel standing on a block, a 10 cm kerb, and a ramp jump that lands
on its wheels.

### Checked against a real car (comma2k19)

[comma2k19](https://github.com/commaai/comma2k19) (comma.ai, MIT licence) records a 2016
Honda Civic's CAN bus and a phone IMU over 33 hours of highway commuting. The car has the
Civic's 2.70 m wheelbase, so `tests/vehicle.rs` replays twelve one-minute Civic drives
(`tests/data/comma2k19.csv`, written by `python/comma2k19.py`, which reads only the few
arrays it needs out of the 10 GB chunks over HTTP range requests): the recorded
steering-wheel angle through the Civic's 15.38:1 ratio, and a cruise controller following
the recorded speed. It compares the simulated yaw rate with the phone gyro's.

The first replay found a real flaw. On the highway the Civic turns only about 0.65 times as
tightly as its wheels point (understeer), and the car turned 0.9 times. Its tyres' cornering
stiffness was exactly proportional to load, which makes understeer cancel out whatever the
weight distribution. Two changes from the textbook fixed it: tyres whose cornering stiffness
grows as load^0.5 (real tyres measure about 0.5 to 0.8), and the Civic's 61% of weight on
the front wheels. The exponent was chosen on 30 drives from chunk 3; the test uses drives
from chunk 5, recorded on other days:

| 30 held-out drives (chunk 5) | Before | After |
|---|---|---|
| Yaw gain, simulated minus recorded (mean of the 21 highway drives) | +0.25 | +0.03 |
| Yaw rate error against the gyro (rms, mean of all 30) | 0.0123 rad/s | 0.0087 rad/s |

Steering geometry alone (no tyre slip) is 0.0142 rad/s off. The committed test replays 12
of these drives and requires the highway yaw gain within 0.05 on average and 0.1 on each
drive; with the old tyres it fails, 0.23 off. The autopilot now adds the
steering an understeering car needs as speed rises (1 + 6·10⁻⁴·v²), as drivers learn to.
Slow, sharp turns read about 0.1 off, as the Civic Touring's variable-ratio steering is
quicker near lock than the fixed 15.38:1 used here.

**Road load, from the EPA.** comma2k19 cannot check the engine or brakes: in its raw CAN
logs the Civic's cruise control (openpilot) is engaged for most of each drive, the driver's
gas pedal reads 0 even while the car speeds up, and the moments a person coasts with
neither pedal are few, slow and mixed with the CVT's engine braking. What it cannot give, the
EPA's coast-down test does: every US car is coasted down from speed in neutral, and the
2016 Test Car List gives the Civic 4-door 1.5 L CVT a road load of 30.64 lbf - 0.0741 lbf/mph
· v + 0.01821 lbf/mph² · v² at 3250 lb. `tests/vehicle.rs` runs the same test on the car:
it coasts from 35 m/s and fits the force from its deceleration. Rolling resistance was 0.015
(textbook) against the Civic's 0.0094, which includes drivetrain friction; drag was within
4%. Both now come from the EPA figures (rolling 0.0094, Cd·A 0.675 m²), and the coast-down
reads 0.0091 and 0.391 N/(m/s)² against 0.0094 and 0.405. The engine itself is still
generic: a 90 kW, five-speed car, not the Civic's 130 kW turbo and CVT.

In the browser it drives itself; arrow keys or WASD take over. It is drawn car-shaped
(an extruded side profile with a glass cabin, rounded edges), with headlights and tail
lights that light up with the simulated brake pedal, and the readout shows gear and rpm; the road has a
dashed centre line and, in the crossing scene, a zebra crossing. It shows load transfer,
body roll, understeer that grows with speed, and the inside front wheel spinning under
full throttle in a tight bend (an open differential sends the torque where grip is least).

### Crossing

`scenes::crossing` puts the car and the walker together. They live in different
simulators, stepped together 16 times a frame with `Robot::touch` between them, so they
collide: a car that fails to stop throws the person along the road and loses the momentum
it gave them (tested against the same run with nobody in the road). The walker is upright
and planar, so it is shoved and dragged rather than thrown over the bonnet. The car's
autopilot is given the person's position and velocity, like a driver's eyes. Anyone on the road, or due on it within 3 s, makes it cap
its speed at √(2·a·d), the most from which braking at a = 6 m/s² still stops it in the
distance d left, aiming to stop with its nose 4 m short. As at a zebra crossing, it also
stops for someone waiting at the kerb, if it can do so gently (at 3 m/s²). It waits while
they cross, then drives on; a new person comes along each time. `tests/vehicle.rs` runs a
minute of it: several stops, never closer than 5.8 m centre to person. The driver never
speeds up toward someone in the way; it lifts off and lets the brakes do the rest.

The person judges the car as people do, through the walker's pace command
(`scenes::pace_for_crossing`): 2 m short of the road they decide, and if the car is under
3.5 s away and not visibly braking they slow to a stop at the kerb and wait; on the road, a
car under 2.5 s away and not braking makes them hurry (1.6 m/s). So most crossings are a
negotiation: the person waits, the car slows, the person goes.

The **Brakes fail** button (`scenes::crossing_brakes_failed`) restarts the scene with the
brake pedal doing nothing, the car placed 145° back round the road at 50 km/h, far enough
off that the person judges it safe to step out. The driver sees them and lifts off, the
person sees it coming and hurries, but coasting cannot stop it: it strikes them at about
45 km/h and slows as it passes them momentum. The timing is staged (starts from 130° to
160° back all lead to an impact); what follows is not. A person knocked down lies still, then gets up and finishes crossing (a new one comes if they are still down after 40 s).

Limits: the tyre is a swept sphere, and a touch further to the side than its 11 cm half
tread counts as beside the tyre, not under it, so the wheel looks straight down instead (a
cylinder cast would do this exactly); the gearbox is automatic only.

## Implicit joint damping

The robot integrator solves `(M + h·D + h²·K) q̈ = forces` each RK4 stage, where D and K
are each joint's own damping and stiffness (joint friction, joint limits, and a motor
past its free speed). Stiff dampers on light links such as a foot otherwise overshoot
every step; a knocked-down walker gained momentum from nothing and slid off at 100 m/s.
`tests/robot.rs` checks that it now comes to rest.

## How the rigid-body engine works

Each 60 Hz step is split into 20 substeps (`World::step` in `src/lib.rs`):

1. **Integrate.** Gravity, then free rotation with RK4 on Euler's equations in the body frame.
2. **Find contacts.** Sphere, box and ground-plane pairs. Box against box uses the
   separating axis test plus face clipping (`src/collide.rs`).
3. **Solve joints** on positions. Rod joints push along the rod's direction at the
   start of the substep (SHAKE), which keeps pendulum energy.
4. **Solve contacts** on positions (XPBD): all normals at once, then Coulomb friction.
5. **Derive velocities** from how far each body actually moved.
6. **Restitution**, and bodies that stay still for half a second fall asleep.

`tests/physics.rs` checks the result against known answers: free fall, the
pendulum period, sliding distance under friction, energy and angular momentum
of a free spinning body, momentum transfer in Newton's cradle.

## What this is not

- Not MuJoCo. No generalized coordinates, actuators, tendons, sensors or MJCF
  model files, and no convex contact solver.
- Shapes are spheres, boxes, capsules and one ground plane; no convex hulls or meshes.
  Capsule against box samples spheres along the capsule, so a box edge can sink a little
  between samples. Joints are rods and ball joints only.
- The broad phase sorts and sweeps along x (1500 scattered bodies run faster than real
  time; checking every pair was 6.6 times slower). It slows when many bodies share an x
  range; a grid or BVH is the next step for a city.
- Stacks are slightly soft (a few mm of sink under an eight-row wall) and rely on
  sleeping to stay perfectly still.

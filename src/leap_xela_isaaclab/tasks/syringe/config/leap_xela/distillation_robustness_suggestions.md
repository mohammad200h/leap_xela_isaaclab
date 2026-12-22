# Making the depth student robust

How to make the depth-camera student (`LeapXelaSyringeDistillDepthRunnerCfg` in
[agents/rsl_rl_distillation_cfg.py](agents/rsl_rl_distillation_cfg.py), with the env in
[distill_env_cfg.py](distill_env_cfg.py)) keep working when:

- the camera's position or orientation is slightly different,
- the hand or the syringe has a different color,
- the syringe is partly transparent.

These are suggestions only; none of them is implemented yet.

## First: what the student actually sees

The student reads only depth (`data_types=["distance_to_image_plane"]`). It never sees color. That changes which of
the four problems matter:

| Change | What it does to a depth image | How much it matters |
|---|---|---|
| Camera moved 1-2 cm or tilted a few degrees | Every pixel moves, and the depths change | **High.** The camera has one fixed pose (`PALM_CAMERA_CFG.offset`), so the CNN may have learned exact pixel positions. |
| Different hand or syringe color | Nothing in sim. On a real RealSense D435, almost nothing, except very dark, shiny or infrared-absorbing surfaces, which leave holes. | Low |
| Transparent syringe | A real stereo or infrared depth sensor returns holes there, or the depth of whatever is behind it. The simulator draws it as solid. | **High.** The largest gap between sim and the real setup. |
| Real sensor artifacts | Today the only noise is independent Gaussian noise on each pixel (`DEPTH_NOISE`). Real depth has holes, ragged object edges and noise that is correlated between neighbouring pixels. | Medium to high |

**Why distillation helps here.** The teacher reads privileged state (the syringe's pose), not the image. So the
image can be randomized as much as needed without retraining the teacher or changing its labels. This is the main
reason NVIDIA's pipelines distill a vision student from a privileged teacher.

## Suggestions, most important first

### 1. Randomize the camera pose every episode
- Move it by about ±1-2 cm and tilt it by about ±3-5°. Vary the field of view by ±2-3°.
- Take the ranges from how accurately the real camera mount is calibrated.
- Do it in a reset event, so each env gets its own pose.
- Optionally, add a small random motion during the episode to cover vibration of the mount.

### 2. Augment the images during training
- Shift and crop the image randomly by a few pixels (from the RAD and DrQ papers, linked below).
- Use the same shift for all `FRAMES_STACKED` frames, or the motion between frames turns into noise.
- Scale and offset the depth values slightly, to cover the real camera's depth calibration error.

### 3. Make the depth noise look like a real sensor's
- Drop pixels to 0 or to `MAX_DEPTH`, more often at object edges, which is where real stereo matching fails.
- Add noise that varies smoothly across the image, not only noise that is independent per pixel.
- Make the noise grow with distance, as a stereo sensor's does.
- Record real D435 images of the setup and compare them with sim images side by side. The comparison shows which
  artifacts to add.

### 4. Simulate the transparent syringe
- Render instance segmentation next to depth, so it is known which pixels belong to the syringe.
- On those pixels, with some probability, put holes, the depth of what is behind the syringe, or noise.
- Vary how much of the barrel is affected, from none of it to most of it.
- The policy then learns not to rely on the barrel's depth. It has to use the hand, the plunger and the joint
  history instead.

### 5. Give the depth student memory again
- The joints student has a GRU. The depth student has no memory, only 3 stacked frames.
- With memory, the policy can rely on the joints for a moment while the image is bad (an occlusion, a burst of
  holes).
- Try a CNN encoder followed by a GRU. rsl_rl's CNN model has no memory, so this may need a small custom model.

### 6. Colors and lighting: only if RGB is added
- For a depth-only student these do nothing; skip them.
- If an RGB student is added, randomize the colors and textures of the hand, the syringe, the table and the
  background, and the lights' intensity and direction. Isaac Lab has events for colors and textures (probably
  `randomize_visual_color` and `randomize_visual_texture_material`; check they exist in this Isaac Lab 3.0 / Newton
  build).

## Research to read

NVIDIA:

- **DextrAH-G: Pixels-to-Action Dexterous Arm-Hand Grasping with Geometric Fabrics** (Lum et al., CoRL 2024).
  <https://arxiv.org/abs/2407.02274>
  The closest to this setup: a privileged RL teacher distilled into a depth-camera student with DAgger, trained in
  Isaac. It uses heavy depth-noise augmentation to work on the real robot.
- **DextrAH-RGB: Visuomotor Policies to Grasp Anything with Dexterous Hands** (Singh et al., 2024).
  <https://arxiv.org/abs/2412.01791>
  The same teacher-student idea, but the student sees stereo RGB, rendered with Isaac Lab's tiled rendering. It
  randomizes camera pose, colors, textures and lighting heavily. The paper to read for robustness to color.
- **DeXtreme: Transfer of Agile In-hand Manipulation from Simulation to Reality** (Handa et al., ICRA 2023).
  <https://arxiv.org/abs/2210.13702>
  Vision-based in-hand cube reorientation. Heavy randomization of both physics and visuals, including automatic
  domain randomization (ADR), which widens the randomization ranges as the policy improves.
- **Training Deep Networks with Synthetic Data: Bridging the Reality Gap by Domain Randomization** (Tremblay et al.,
  CVPR Workshops 2018). <https://arxiv.org/abs/1804.06516>
  The original NVIDIA work on random textures, lighting and distractor objects so a network trained on sim images
  works on real ones.
- **Deep Object Pose Estimation for Semantic Robotic Grasping of Household Objects (DOPE)** (Tremblay et al., CoRL
  2018). <https://arxiv.org/abs/1809.10790>
  Applies that randomization, mixed with photorealistic images, to estimating object pose.
- **FoundationStereo: Zero-Shot Stereo Matching** (Wen et al., CVPR 2025). <https://arxiv.org/abs/2501.09898>
  A stereo depth model that handles transparent and reflective surfaces much better than the depth the D435
  computes itself. Run it on the D435's infrared stereo pair at deployment to shrink the transparency gap on the
  real side.
- **FoundationPose: Unified 6D Pose Estimation and Tracking of Novel Objects** (Wen et al., CVPR 2024).
  <https://arxiv.org/abs/2312.08344>
  A different design: estimate the syringe's 6D pose (position and orientation) with this model, and give that to a
  student whose inputs look more like the teacher's. The vision part is ready-made and needs no training.
- **Cosmos-Transfer1: Conditional World Generation with Adaptive Multimodal Control** (NVIDIA, 2025).
  <https://arxiv.org/abs/2503.14492>
  Turns simulated RGB frames into photorealistic ones, to train RGB students on more realistic images. Only
  relevant if an RGB student is added.

Not NVIDIA, but useful:

- **Reinforcement Learning with Augmented Data (RAD)** (Laskin et al., NeurIPS 2020).
  <https://arxiv.org/abs/2004.14990>
- **Image Augmentation Is All You Need: Regularizing Deep Reinforcement Learning from Pixels (DrQ)** (Kostrikov et
  al., ICLR 2021). <https://arxiv.org/abs/2004.13649>
  Both show that small random shifts and crops of the image make pixel policies much more robust (suggestion 2).
- **ClearGrasp: 3D Shape Estimation of Transparent Objects for Manipulation** (Sajjan et al., Google, ICRA 2020).
  <https://arxiv.org/abs/1910.02550>
  Fills in the depth of transparent objects from RGB. Another way to repair the real depth image of the syringe.

The paper titles and links were checked against arXiv. The method details above (what noise each paper uses,
exactly what it randomizes) were written from memory; check them in the papers.

## Measuring robustness

Don't judge robustness from the training curve. After training, vary one disturbance at a time and plot success
rate against its size:

- camera offset [cm]
- camera tilt [degrees]
- fraction of the syringe's pixels made transparent
- pixel dropout rate

Go past the training ranges too. Whichever disturbance breaks the student first is where more randomization is
needed.

## Suggested first round

1. Camera pose randomization (suggestion 1).
2. Shift augmentation (suggestion 2).
3. Dropout of the syringe's pixels (suggestion 4).

These three cover the two largest risks: camera placement and transparency.

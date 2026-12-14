# How many cameras, and where, for live Gaussian splatting

English | [日本語](README.ja.md)

Code, raw results and papers for a study of camera count and placement when a person moving in a known area is
captured with a sparse multi-camera rig and streamed as 3D/4D Gaussian Splatting. A training-free geometric score
*Q* (angle from each viewer to the nearest selected camera that sees a surface point, requiring two views) predicts
reconstruction quality, ranks layouts, and drives a camera planner that outputs the camera count and layout for a
venue and target PSNR in minutes on a CPU.

| Paper | Files |
| --- | --- |
| Full paper (Japanese, English title and abstract, 18 pages): *Minimum Number and Placement of Cameras for Live Gaussian Splatting Streaming of Dynamic Scenes: A Study with a Training-Free Quality Predictor* | [`paper/paper.pdf`](paper/paper.pdf), HTML source [`paper/paper.html`](paper/paper.html), figures [`paper/figs/`](paper/figs), numbers [`paper/tables.json`](paper/tables.json) |
| Short conference version (IEEE format, English and Japanese): *When Does Optimizing Camera Placement Help? A Training-Free Quality Score for Placing a Few Cameras around Moving People in Gaussian Splatting* | [`paper2/main_en.pdf`](paper2/main_en.pdf), [`paper2/main_ja.pdf`](paper2/main_ja.pdf), sources and number provenance in [`paper2/README.md`](paper2/README.md) |

Every number and figure in both papers is generated from the result files in this repository by
`make_figures.py` (full paper) and `paper2/make_tables.py` (conference version).

## Main results (full paper)

| Result | Value |
| --- | --- |
| Rank correlation of *Q* with subject PSNR (363 synthetic runs) | 0.912 (camera count alone: 0.851) |
| Correct order of two layouts with the same camera count (seed-averaged, 212 pairs, `reanalysis.py`) | *Q* 0.88 [0.85, 0.91]; angle term only 0.87; even-spacing rule 0.66 |
| Layout optimised on 15 viewers (all-around, 8 cameras) | −1.01 dB vs. an evenly spaced ring (overfitting) |
| Layout optimised on dense viewers (all-around) | converges to the ring (within ±0.05 dB) |
| Stage (audience on one 180° side), cameras needed for 26 dB | full ring 12 → 8 when concentrated on the audience side, among the tested counts 4, 6, 8, 12 (an evenly spaced front ring also needs 8) |
| Stage with the cameras on a straight line (Experiment 4, 196 runs) | viewers inside the angle the line subtends (±45°) reach 26 dB with 8 cameras, as with the front arc; viewers outside it level off at 17.1–17.9 dB from 6 cameras on (one line length tested). Even spacing is best on the line; maximising the worst side of *Q* pushes cameras to the ends chasing unreachable viewers and loses 1.1–3.3 dB |
| Minimum camera count predicted by *Q* calibrated on the other setting | 11 of 15 correct (misses by one step) |
| 3× longer training (15000 iterations) | mean −0.11 dB, max 0.36 dB; conclusions unchanged |
| Real data, front-facing (Neural 3D Video, one scene/frame, 6–8 cameras) | even spacing best (6 cameras 24.0 dB); *Q*-optimised layouts worse |
| Real data, all-around (CMU Panoptic, one person, 4 evaluation states) | *Q*-optimised layouts beat the three rules fixed in advance by +0.51 to +0.64 dB on average (12–14 of 16 cases), but the best rule chosen after seeing the results by only +0.15 dB |
| Planner error on unseen motion states | 1.11 dB with the pre-registered calibration (15 layouts); 0.66 dB after adding an arc term (18 layouts, post hoc) |

## Camera planner

```
python planner.py --arc 180 --target 26                # stage: audience in front, 180 deg
python planner.py --arc 360 --target 26 --people 2     # all-around
python planner.py --arc 120 --arc-center 90 --metric p10 --target 23
```

Options include `--arc`, `--arc-center`, `--people`, `--area-r` (radius people move in, m), `--cam-r` (camera
circle radius, m), `--metric mean|p10`, `--margin`, `--mbps-per-cam`, `--out`. It writes `<out>.json` (all
candidates and predictions per camera count) and `<out>.png` (top view); examples: `plan_stage.*`, `plan_arena.*`.
The calibration (`planner_calibration.json`) matches this study's reconstruction setting (per-state 3DGS, 5000
iterations, 320 px); recalibrate with `calibrate_planner.py` for other methods and keep a 0.5–1 dB margin.
`python test_planner.py` runs a small self-check.

## Repository layout

| Files | Purpose |
| --- | --- |
| `make_scene.py` | Blender script: synthetic scene (procedural people), 48 candidate cameras, 30 viewer cameras, surface-point visibility |
| `train.py` | Per-state 3DGS with gsplat on a camera subset; evaluation (subject PSNR, PSNR, SSIM, LPIPS) |
| `proxy.py`, `proxy2.py` | Training-free score *Q* (and *Q*_res for multi-radius rigs), CVaR objective, simulated annealing, layouts |
| `run.py`, `run_heldout.py` | Experiment 1: quality vs. camera count; greedy-placement overfitting check |
| `exp2.py` | Experiment 2: all-around, annealing vs. ring (sparse / dense optimiser viewers) |
| `exp3.py`, `sa_from360.py` | Experiment 3: stage (audience on one side), cameras on the front arc |
| `exp6.py`, `analyze_exp6.py` | Experiment 4 of the full paper: stage audience, cameras on a straight line (same states and viewers as Experiment 3) |
| `exp4.py`, `exp5.py` | Wider rig (3 radii; conference version) and real 360° dome (CMU Panoptic; both papers) |
| `reverify.py` | 3× longer training and LPIPS re-check |
| `prep_real.py`, `prep_real_sfm.py`, `real_init.py`, `run_real.py`, `run_real_seeds.py` | Real data (Neural 3D Video): preparation, per-pair triangulated initialisation, runs |
| `prep_panoptic.py` | Real data (CMU Panoptic): preparation |
| `planner.py`, `calibrate_planner.py`, `validate_planner.py`, `final_check_planner.py`, `test_planner.py` | Planner, its calibration and validation on fresh motion states |
| `make_figures.py`, `paper2/make_tables.py` | All figures and paper numbers |
| `reanalysis.py`, `proxy_ablation.py`, `predict_minN.py`, `analyze*.py`, `heldout_table.py`, `eval_planner_val.py` | Analyses feeding the papers (JSON outputs, printed tables) |
| `results*.jsonl` | Raw results of every trained run (per-viewer values) |
| `layouts*.json` | Camera layouts used |
| `*_summary.json`, `reanalysis.json`, `proxy_ablation.json`, `predict_minN.json`, `analysis_v2.json`, `planner_calibration*.json` | Analysis outputs |

`results_real_randinit.jsonl` and `results_real_fill.jsonl` record the failed real-data initialisations discussed
in Sec. 6.9 of the full paper: random initial points inside the capture volume (`train.train_eval(..., init=None)`,
7000 iterations), and triangulated points topped up with frustum-random points (`real_init.init_for(m, S,
min_pts=...)`). They were produced with `run_real.py` using those initialisations instead of the default.

## Reproducing

Tested on Windows 11, Python 3.10, PyTorch 2.4.1 + CUDA 12.1, RTX 3060 Ti (8 GB), Blender 5.2.
Run everything from the repository root.

### Figures and numbers only (no GPU, no data)

```
pip install numpy scipy matplotlib
python make_figures.py              # paper/figs/*.png, paper/tables.json
python eval_planner_val.py          # planner_val_summary.json
python analyze_reverify.py          # reverify_summary.json
python predict_minN.py              # predict_minN.json
python calibrate_planner.py         # planner_calibration*.json
cd paper2 && python make_tables.py  # paper2/gen/*.tex
```

`reanalysis.py`, `proxy_ablation.py`, `analyze_v2.py` and `analyze_real.py` also need the rendered scene metadata
(`data*/…/meta.npz`), so they require the data steps below. Figure fonts are Yu Gothic / MS Gothic (Windows); on
other systems change `font.family` in `make_figures.py`.

### Environment

```
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
.venv\Scripts\python -m pip install "https://github.com/nerfstudio-project/gsplat/releases/download/v1.5.2/gsplat-1.5.2+pt24cu121-cp310-cp310-win_amd64.whl"
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install opencv-python-headless   # real data only
```

### Synthetic experiments

Rendered datasets are not distributed; `make_scene.py` regenerates them (give Blender an
absolute output path).

```
blender -b -P make_scene.py -- <abs>/data                  # Exp. 1: 3 hand-designed states
blender -b -P make_scene.py -- <abs>/data2 12 7            # Exp. 2: 12 random states
set STAGE=1& blender -b -P make_scene.py -- <abs>/data3 15 7   # Exp. 3: stage, 15 states
set STAGE=1& set LINE=1& blender -b -P make_scene.py -- <abs>/data8 15 7   # Exp. 4: straight-line rig, same states

python run.py 5000; python run_heldout.py                  # Exp. 1
python exp2.py; python exp2.py dense                       # Exp. 2 (a), (b)
python exp3.py; python sa_from360.py                       # Exp. 3
python exp6.py; python analyze_exp6.py                     # Exp. 4 (straight line)
python reverify.py                                         # re-verification
python proxy_ablation.py; python reanalysis.py; python predict_minN.py
```

Wider rig (conference version):

```
set RADII=2.5,4,6& set OPTVIEW=1& blender -b -P make_scene.py -- <abs>/data6 15 11
set RADII=2.5,4,6& set OPTVIEW=1& set MOTION=biased& blender -b -P make_scene.py -- <abs>/data7 15 12
python exp4.py data6; python exp4.py data7; python analyze_v2.py
```

Planner validation on fresh states:

```
set STAGE=1& blender -b -P make_scene.py -- <abs>/data4 6 99
blender -b -P make_scene.py -- <abs>/data5 6 98
python calibrate_planner.py
python planner.py --arc 180 --target 26 --out plan_stage
python planner.py --arc 360 --target 26 --out plan_arena
python validate_planner.py; python final_check_planner.py; python eval_planner_val.py
```

### Real data (download separately)

- **Neural 3D Video** (Li et al., CVPR 2022; CC BY-NC 4.0): download `cook_spinach` from
  https://github.com/facebookresearch/Neural_3D_Video (releases) and unzip it.
  ```
  python prep_real.py <unzipped>/cook_spinach     # -> data_real/
  python prep_real_sfm.py
  python run_real.py; python run_real_seeds.py; python analyze_real.py
  ```
- **CMU Panoptic Studio** `171204_pose1_sample` (non-commercial research use): download with the Panoptic
  toolbox (http://domedb.perception.cs.cmu.edu/, https://github.com/CMU-Perceptual-Computing-Lab/panoptic-toolbox)
  into `data_panoptic/raw/`: `calibration_171204_pose1_sample.json`, `hdPose3d_stage1_coco19.tar`, and the HD videos
  `hd_00_00.mp4` … `hd_00_30.mp4`.
  ```
  python prep_panoptic.py data_panoptic/raw data_panoptic
  python exp5.py data_panoptic
  ```

Then regenerate figures and numbers as above. Most training scripts append to their `results*.jsonl` file and skip layouts
already present, so delete (or move) a results file to rerun it from scratch.

## Licence and credits

Code and results: MIT, see [`LICENSE`](LICENSE). Papers (`paper/` and `paper2/`: sources, figures, PDFs): [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Third-party data, software and fonts are listed in
[`CREDITS.md`](CREDITS.md); no third-party data is included in this repository.

Author: Konosuke Yamasaki (konosukemsaki@gmail.com), School of Game Development and Extended Reality, Asia Pacific
University of Technology & Innovation, Kuala Lumpur, Malaysia.

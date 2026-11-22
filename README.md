# Reset Dependence Is Embodied: Training Protocol Changes Which Morphologies Appear Optimal

[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://reset-dependence.github.io/paper.pdf)
[![Project Page](https://img.shields.io/badge/Project-Page-0f9d58.svg)](https://reset-dependence.github.io/)
[![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-orange.svg)](https://openreview.net/forum?id=w3aoxSAAcH)
[![Run records](https://img.shields.io/badge/Run%20records-v1.1.2-6f42c1.svg)](https://github.com/kevinxqiu/reset-dependence/releases/tag/v1.1.2)
[![CI](https://github.com/kevinxqiu/reset-dependence/actions/workflows/ci.yml/badge.svg)](https://github.com/kevinxqiu/reset-dependence/actions/workflows/ci.yml)
[![Code: MIT](https://img.shields.io/badge/Code-MIT-green.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/Data-CC%20BY%204.0-lightgrey.svg)](dataset/README.md)
[![Python 3.10 to 3.14](https://img.shields.io/badge/Python-3.10%20to%203.14-blue.svg)](requirements-analysis.txt)

Kevin Qiu<sup>1</sup>, Zhao Yang<sup>2</sup>, Marek Cygan<sup>1</sup><br>
<sup>1</sup>University of Warsaw, <sup>2</sup>Vrije Universiteit Amsterdam<br>
NeurIPS 2026, Evaluations & Datasets Track

**Reset Dependence Is Embodied** shows that the reset rule used to train
controllers, the height at which a falling robot's episode ends, can change
which bodies a robot co-design benchmark ranks best. We train PPO controllers
for the 100 UNIMAL bodies of MetaMorph's benchmark under three rules
(Reset-free, τ = 0; Standard, τ = 0.20; Strict, τ = 0.50), three seeds each,
and score all 900 controllers with the same evaluator.

<p align="center">
  <img src="docs/images/rollouts_floor_a.gif" width="85%"
       alt="The Floor A body in three rows, one per reset rule. Under Reset-free it makes no forward progress, under Standard it walks about 47 m, and under Strict its episode ends at step 9.">
</p>
<p align="center"><i>The same body after training under each reset rule (illustrative retrains): it makes no forward progress under Reset-free, walks under Standard, and its Strict episode ends at step 9.</i></p>

## Highlights

- **The reset rule reorders the bodies.** After Strict and Reset-free
  training, the rankings of all 100 bodies correlate at Spearman ρ = 0.21,
  against about 0.89 if seed noise were the only difference.
- **Reset dependence is embodied.** Without fall resets, bodies evolved on
  flat ground lose 45% of their per-step reward relative to Standard
  training, and bodies evolved on variable terrain 16%.
- **Selecting for robustness costs little.** Bodies chosen by their worst
  reward across the three rules keep at least 91% of each rule's best reward
  in sample.

This repository holds the training and analysis code, and its release holds
the run records. From the released run records, one seeded CPU script recomputes
2,401 values, among them nearly every statistic that the paper reports for the
UNIMAL bodies, in a few minutes and without any GPU training.

## Installation

The analysis runs on a CPU with Python 3.10 to 3.14. These commands install
it, download the run records and fetch the 100 UNIMAL body files:

```bash
git clone https://github.com/kevinxqiu/reset-dependence && cd reset-dependence
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements-analysis.txt

gh release download v1.1.2 -R kevinxqiu/reset-dependence \
    -p runs.zip -p logs.zip -p panels.zip -p SHA256SUMS
sha256sum -c SHA256SUMS
unzip -q runs.zip && unzip -q logs.zip && unzip -q panels.zip
python scripts/fetch_unimal_assets.py   # 100 body files, hash-checked
```

Without the GitHub CLI, download the four files from the
[release page](https://github.com/kevinxqiu/reset-dependence/releases/tag/v1.1.2).
The body files are not redistributed, because their upstream repositories
declare no license; the script downloads them from the archive that the
MetaMorph README links and checks each file against
`assets/unimals_100/SHA256SUMS`.

## Recompute the paper's numbers

```bash
python scripts/camera_ready_numbers.py --out-json numbers.json --out-md numbers.md
python scripts/check_numbers.py numbers.json
# 2401 values compared: 2401 match, 0 differ; ...
```

The first command takes a few minutes on a laptop CPU. Its bootstraps and
permutation tests are seeded, so `check_numbers.py` finds every value equal to
the recorded [`records/camera_ready_numbers.json`](records/camera_ready_numbers.json)
up to floating-point rounding, and
[`records/camera_ready_numbers.md`](records/camera_ready_numbers.md) defines
each value and lists the printed numbers that the script does not recompute.
The main results:

| Result | Paper | Value |
| --- | --- | --- |
| Spearman ρ between the rankings after Reset-free and Strict training | Table 2 | 0.21 [−0.02, 0.40] |
| The same ρ if seed noise were the only difference | Table 2 | 0.89 [0.84, 0.92] |
| Per-step reward kept after Reset-free training, relative to Standard (Floor, VT) | Table 1 | 0.55, 0.84 |
| ρ between SAC and PPO per-body Strict to Reset-free ratios (23 bodies) | Section 4.5 | 0.75 [0.41, 0.93] |
| Smallest retention of the bodies chosen by their worst protocol, in sample | Table 3 | 91.4 to 92.8% |

Brackets are 95% bootstrap intervals over bodies.

## Figures and other analyses

```bash
python scripts/figures/make_figures.py
python scripts/figures/make_figures.py --render
```

The first command redraws Figures 2 to 9 and 12 in about a minute, and
`--render` adds the MuJoCo scenes of Figures 1, 10, 11 and 13 (with EGL, or
`MUJOCO_GL=osmesa` on a machine without it).
[docs/REPRODUCE.md](docs/REPRODUCE.md) maps every figure to its script and
covers the other analyses: the SAC panel, the planned tests, the panels in
other design spaces and the Croissant check.

## Run records

The archives of release v1.1.2 are under CC BY 4.0.

| Archive | Size | Contents |
| --- | --- | --- |
| `runs.zip` | 2.4 MB | Run summaries of the UNIMAL panels and of a panel on four existing legged robots (3,306 runs) as JSON and as one CSV table, morphology features, simulation probe records and the joint traces behind Figures 1, 5 and 13 |
| `logs.zip` | 9.7 MB | The training logs that were kept |
| `panels.zip` | 1.1 MB | Per-cell results, specifications and frozen reports of the panels in Humanoid, Ant and Evolution Gym bodies (5,860 runs) |

The data card, [dataset/README.md](dataset/README.md), documents every field,
how the runs were made and the known issues, and
[dataset/croissant.json](dataset/croissant.json) describes the records in
Croissant 1.1 with the Responsible AI fields.

## Training

Retraining is not needed to check the results. It needs a CUDA GPU and
Python 3.12 with the pins in `requirements-training.txt` (JAX 0.9.2 with
CUDA 12, MuJoCo MJX 3.6.0, Brax 0.14.2), in a separate environment:

```bash
python3.12 -m venv .venv-train && . .venv-train/bin/activate
pip install -r requirements-training.txt
python scripts/train_mjx.py --threshold 0.20 --seed 42 --start_idx 0 --end_idx 1 \
    --out_dir retrain/standard_seed42 --save-checkpoints
# -> retrain/standard_seed42/results.json and checkpoints/
```

`--threshold` is τ (0 for Reset-free, 0.20 for Standard, 0.50 for Strict),
`--start_idx` and `--end_idx` select bodies, and the other defaults are the
corpus settings of the paper's Table 4. Use a new `--out_dir`, because the
trainer skips bodies that its output folder already holds. One run of 5M
environment steps takes about an hour on one GPU, and the 900-run corpus took
about 980 GPU-hours. No policy checkpoint was saved for a reported UNIMAL
panel. `scripts/train_mjx.py` is the maintained trainer of the later panels
([docs/REPRODUCE.md](docs/REPRODUCE.md#6-retraining) explains how it differs
from the corpus trainer); to repeat the corpus as it was run, use the
corpus-era trainer in [corpus_revision/](corpus_revision/README.md), and
[slurm/README.md](slurm/README.md) maps every SLURM recipe to the panel it
produced.

## Repository structure

```
scripts/
  camera_ready_numbers.py   recomputes 2,401 values behind the paper
  check_numbers.py          compares a recomputation with records/
  fetch_unimal_assets.py    downloads and checks the 100 UNIMAL body files
  train_mjx.py              PPO trainer (JAX, MuJoCo MJX)
  train_sac_mjx.py          SAC trainer (Brax)
  review_panels.py          recomputes the reports of the other-design-space panels
  figures/                  plotting and rendering code; make_figures.py draws every figure
records/                    planned-test specifications and reports, recorded outputs
dataset/                    data card, Croissant metadata and record loader
corpus_revision/            trainer revisions and launchers that produced the corpus
slurm/                      launch recipe of every panel
assets/unimals_100/         hashes of the 100 UNIMAL body files
docs/                       reproduction guide and README images
fonts/                      Lato for the render labels (SIL Open Font License)
```

## Citation

```bibtex
@inproceedings{qiu2026reset,
  title     = {Reset Dependence Is Embodied: Training Protocol Changes Which Morphologies Appear Optimal},
  author    = {Qiu, Kevin and Yang, Zhao and Cygan, Marek},
  booktitle = {Advances in Neural Information Processing Systems (Evaluations and Datasets Track)},
  year      = {2026}
}
```

If you use the UNIMAL bodies, please also cite DERL and MetaMorph (see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

## License

The code is released under the MIT license ([LICENSE](LICENSE)) and the run
records under CC BY 4.0 ([dataset/LICENSE](dataset/LICENSE)). The UNIMAL body
files are not covered by either license.

## Acknowledgments

The 100 bodies are MetaMorph's UNIMAL-100 benchmark, chosen from the bodies
that [DERL](https://github.com/agrimgupta92/derl) evolved, and they are
fetched from the archive that the
[MetaMorph](https://github.com/agrimgupta92/metamorph) README links. Training uses [MuJoCo MJX](https://github.com/google-deepmind/mujoco),
[Brax](https://github.com/google/brax) and [JAX](https://github.com/jax-ml/jax).

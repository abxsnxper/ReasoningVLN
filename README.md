# ReasoningVLN

Do vision-language models that *explain* their navigation decisions actually ground those explanations in what they see?

This repository contains the code and analysis for a thesis on **grounded reasoning in Vision-and-Language Navigation in Continuous Environments (VLN-CE)**. A zero-shot VLM agent follows natural-language instructions through Matterport3D buildings in the Habitat simulator. At every step it outputs an action together with a structured trace: the part of the instruction it is following, the landmarks it relies on, and their spatial relations. A verifier the agent never sees then checks each cited landmark against the simulator's ground-truth semantics and depth.

```
              ┌────────────────────── agent ──────────────────────┐
RGB frame ──► │ perceiver (VLM) ─► landmark list ─► reasoner (LLM) │ ─► action + trace ─► Habitat
              └───────────────────────────────────────────────────┘          │
semantic + depth (hidden from the agent) ──────────► verifier ◄──────────────┘
                                                        └─► grounding metrics
```

The diagram shows the main condition, V6. Its reasoner is image-blind, so perception errors and reasoning errors can be separated, and the perceiver can be swapped for ground truth.

## Findings

- **Reasoning sounds grounded but mostly isn't.** The reasoner quotes the instruction correctly (94–100%), but only 16–36% of the landmarks it cites are actually visible.
- **The errors come from perception.** The perceiver misses 59–70% of visible landmarks, and 66–84% of its claims are wrong. With ground-truth perception, nearly all cited landmarks are visible.
- **Fixing perception alone does not fix navigation.** Ground-truth perception changed the action on 50% of 50 corrected steps, but 10 got better, 9 got worse and 31 showed no difference in distance to goal.
- **Navigation success is low throughout.** Success rate is 0–17% across conditions, on 30–44 episodes per run.

Full numbers with confidence intervals: [`analysis/numeric_summary.md`](analysis/numeric_summary.md) and [`results_table.csv`](results_table.csv).

> The standard 40 `val_unseen` episodes all come from **one building**. For broader claims, use the 44-episode, 11-building multi-scene manifest (below).

## Setup

You need conda, about 20 GB of disk, approved Matterport3D access, and a [DashScope](https://www.alibabacloud.com/help/en/model-studio/) API key. The project was developed on macOS (Apple silicon) with Python 3.9, habitat-sim 0.3.3 and habitat-lab 0.3.3.

### 1. Clone the repository

```bash
git clone https://github.com/abxsnxper/ReasoningVLN.git
cd ReasoningVLN
```

### 2. Install the simulator (habitat-sim)

```bash
conda create -n habitat python=3.9 "cmake>=3.14"
conda activate habitat
conda install habitat-sim=0.3.3 withbullet -c conda-forge -c aihabitat
```

On a Linux machine without a display, add `headless` to the last command.

### 3. Install habitat-lab

Clone it **inside this repository, as `habitat-lab/`**. The scripts change into that directory and resolve all data paths from it.

```bash
git clone https://github.com/facebookresearch/habitat-lab.git
git -C habitat-lab checkout 0fb6f43ffe806a8088a171b036336c093bcf604e   # commit used here
pip install -e habitat-lab/habitat-lab
pip install -r requirements.txt
```

### 4. Download the Matterport3D scenes

R2R-CE runs in Matterport3D (MP3D) buildings, which are licensed separately.

1. Sign the Terms of Use and request access on the [Matterport3D page](https://niessner.github.io/Matterport/). You will receive `download_mp.py`.
2. Download only the Habitat version of the scenes. The script needs Python 2.7:

   ```bash
   python2.7 download_mp.py --task habitat -o /path/to/mp3d_download
   ```

3. Unzip the downloaded archive so that each scene is at `habitat-lab/data/scene_datasets/mp3d/{scene}/`. There should be 90 scenes, each with these files:

   ```
   {scene}.glb   {scene}.house   {scene}.navmesh   {scene}_semantic.ply
   ```

The verifier needs `.house` and `_semantic.ply`. Without them, landmarks cannot be checked.

### 5. Download the R2R-CE episodes

This project uses `R2R_VLNCE_v1-3` from [VLN-CE](https://github.com/jacobkrantz/VLN-CE) (3 MB; the preprocessed version is not needed).

```bash
pip install gdown
cd habitat-lab
gdown 1T9SjqZWyR2PCLSXYkFckfDeIs6Un0Rjm -O R2R_VLNCE_v1-3.zip
mkdir -p data/datasets/vln/mp3d/r2r
unzip R2R_VLNCE_v1-3.zip -d data/datasets/

# Habitat looks for the episodes under vln/mp3d/r2r/v1
ln -s ../../../R2R_VLNCE_v1-3 data/datasets/vln/mp3d/r2r/v1
cd ..
```

If gdown fails, use the [Google Drive page](https://drive.google.com/file/d/1T9SjqZWyR2PCLSXYkFckfDeIs6Un0Rjm/view). The result should look like this:

```
ReasoningVLN/
└── habitat-lab/
    └── data/
        ├── datasets/
        │   ├── R2R_VLNCE_v1-3/{train,val_seen,val_unseen,test}/{split}.json.gz
        │   └── vln/mp3d/r2r/v1 -> ../../../R2R_VLNCE_v1-3
        └── scene_datasets/
            └── mp3d/{scene}/{scene}.glb, .house, .navmesh, _semantic.ply
```

Dataset paths are set in [`configs/vln/r2r_grounding.yaml`](configs/vln/r2r_grounding.yaml).

### 6. Add your API key

```bash
cp .env.example .env      # then set DASHSCOPE_API_KEY
```

The default endpoint is Singapore/international. Set `DASHSCOPE_BASE_URL` if your key belongs to another region.

### 7. Check the installation

```bash
python -m unittest discover -s tests              # no simulator or API calls
python scripts/smoke_dashscope.py                 # one API call
python scripts/check_assets.py --split val_unseen # data, semantic sensor, vision model
```

`check_assets.py` also prints the recommended `--sem-key`; the default is `index`.

## Running the agent

Runs call a paid API: V6 makes at least two model calls per step, for up to 60 steps per episode. Start with the smoke test.

```bash
# 2 val_seen episodes with per-step diagnostics
python scripts/run_vln.py --condition V6 --smoke

# 40 val_unseen episodes
python scripts/run_vln.py --condition V6 --split val_unseen --episodes 40

# Ground-truth perception instead of a VLM perceiver
python scripts/run_vln.py --condition V6 --perceiver-model ground_truth
```

Multi-scene evaluation, 4 episodes from each of 11 buildings:

```bash
python scripts/make_multiscene_manifest.py
python scripts/run_vln.py --condition V6 --split val_unseen \
    --manifest manifests/unseen_multiscene_44.json \
    --out outputs/v6_multiscene/val_unseen_multiscene/traces.jsonl
```

> **Runs do not resume.** Starting a run overwrites earlier output at the same path. Always pass a separate `--out` for manifest runs, or they replace the standard `val_unseen` results.

If you see `WARN: semantic env failed`, the run has fallen back to RGB only and its grounding metrics are not usable. Recheck step 4.

### Conditions

| ID | Description |
|---|---|
| V0 | Action only, no reasoning trace |
| V1 | Action with a grounded reasoning trace |
| V2 | V1 with the passive verifier (logs only, never changes the action) |
| V3 | V1 with a conservative gate for invalid output, early stops and near obstacles |
| V5 | V1 that asks the model to reconsider ungrounded steps |
| V6 | Separate perceiver and image-blind reasoner (**main condition**) |
| V6_1 | V6 with sub-goal memory and a stricter loop-breaker |
| V7 | Best-of-N sampling, reranked by the verifier |

V3 uses the true distance to goal, and V5 and V7 use ground-truth verification while running, so treat them as diagnostics rather than deployable agents. Options for V6 such as `--progress-memory`, `--region-line`, `--route-cue` and `--decision-doubt` are described in `python scripts/run_vln.py --help`.

## Results and metrics

Each run writes to `outputs/<run_id>/<split>/`:

- `traces.jsonl`: one record per step, with the trace, action and verifier result
- `traces_episodes.jsonl`: one record per episode, with the navigation metrics

```bash
python scripts/aggregate.py --runs outputs        # writes results_table.csv
```

| Metric | Meaning |
|---|---|
| SR | Success rate: the agent stopped within 3 m of the goal (standard R2R-CE) |
| OSR | Oracle success: came within 3 m at any point |
| SPL | Success weighted by path length |
| LSR | Share of cited landmarks that are actually visible |
| ILA | Share of cited instruction spans that are in the instruction |
| UAR | Share of steps with at least one unsupported claim |
| PSR | Share of the perceiver's landmarks that are present |

> Use SR from `aggregate.py`. The `success` value stored in the episode files and printed during runs uses Habitat's default 0.2 m radius, so it is almost always 0.

## Repository layout

```
src/vln_grounding/   agent, prompts, verifier, gates and metrics
scripts/             run, evaluate, build datasets and probe perception
analysis/            analysis scripts and their result tables
configs/             conditions, verifier thresholds and dataset paths
manifests/           fixed episode lists
tests/               unit tests (no simulator or network needed)
runs/                traces from physical runs on a Pioneer robot
thesis_assets/       thesis figures
semantic_env.py      Habitat environment with semantic and depth sensors
```

Most scripts in `analysis/` read `outputs/`, which is not included, so they need your own runs first. Fine-tuning data is also not included; the `scripts/build_*_dataset.py` and `scripts/collect_dagger.py` scripts generate it. Camera frames from the physical runs are withheld for privacy.

## Acknowledgements

This project builds on [Habitat](https://github.com/facebookresearch/habitat-lab), [Matterport3D](https://niessner.github.io/Matterport/), [R2R](https://bringmeaspoon.org/) and [VLN-CE](https://github.com/jacobkrantz/VLN-CE). Matterport3D scenes and data derived from them are subject to the [Matterport3D Terms of Use](http://kaldir.vc.in.tum.de/matterport/MP_TOS.pdf). If you use the R2R-CE task, please cite:

```bibtex
@inproceedings{krantz_vlnce_2020,
  title={Beyond the Nav-Graph: Vision and Language Navigation in Continuous Environments},
  author={Jacob Krantz and Erik Wijmans and Arjun Majundar and Dhruv Batra and Stefan Lee},
  booktitle={European Conference on Computer Vision (ECCV)},
  year={2020}
}
```

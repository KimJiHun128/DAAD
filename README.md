# DAAD-CTCA

DAAD-CTCA is a normal-only anomaly detection method for coronary CT
angiography (CTCA) cross-sections. It extends SimpleNet's pretrained feature
extractor, feature adapter, and discriminator with CTCA patient splits,
image-level augmentation (ILA), feature-level augmentation (FLA), feature
selection (FS), and patient-level evaluation.

## Installation

On Linux with an NVIDIA GPU and a CUDA-compatible driver, create a Python 3.10
environment from the repository root. The requirements pin PyTorch 2.4.1 and
Torchvision 0.19.1 with CUDA 12.1 runtime packages.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The first run needs access to the public pretrained backbone weights if they
are absent from the PyTorch cache.

## Dataset and cross-validation

Supply your own prepared CTCA cross-section images. The repository does not
distribute the ASOCA dataset or prepared patient images. Place images directly
in each patient directory and use filenames that sort in the intended
cross-section order. The loader accepts `.png`, `.jpg`, and `.jpeg`.

```text
CTCA_8/
  test/
    N_1/
      0001.png
      0002.png
    ...
    N_20/
    D_1/
    ...
    D_20/
```

Each fold trains on 15 normal subjects and tests on five held-out normal
subjects plus all 20 diseased subjects. Both training streams use images
from the same 15 normal subjects. The `test/` directory name is part of the
on-disk layout for both training and testing.

| Fold | Held-out normal subjects |
| --- | --- |
| 1 | `N_1` through `N_5` |
| 2 | `N_6` through `N_10` |
| 3 | `N_11` through `N_15` |
| 4 | `N_16` through `N_20` |

## Main experiment settings

The main run uses pretrained ResNet18 features from `layer2` and `layer3`, a
256 → 256 feature adapter, patch size 3, stride 2, batch size 1024, resize 48
and center crop 36. Training runs for up to 10 outer epochs with one
discriminator pass per outer epoch. It can stop after three epochs without
an improvement in training loss greater than 0.00001. Evaluation loads the
saved best-loss checkpoint when it exists.

The discriminator uses margin 0.5 and Adam with learning rate 0.0002 and
weight decay 0.00001. The adapter uses AdamW with learning rate 0.0001 and
PyTorch's default weight decay of 0.01.

- **ILA.** `--real_aug 1` enables brightness and contrast jitter of 0.2,
  horizontal and vertical flips with probability 0.5 each, and random affine
  rotation of ±30°, translation up to 20% per axis, and scale 0.8–1.2.
  `--fake_aug 1` enables salt and pepper blocks, local elliptical
  distortion, and elastic transformation with alpha 40 and sigma 3.
  Setting either flag to 0 disables augmentation for that stream.
- **FLA.** `--true_fla` and `--false_fla` select the real and fake modes.
  Mode 0 passes through the original features. Mode 1 adds Gaussian noise.
  Modes 2 and 3 append interpolated or extrapolated features, respectively.
  Mode 5 returns the interpolation and extrapolation sets. Mode 6 builds
  those two sets from noise-perturbed features. Interpolation and
  extrapolation use lambda 0.5 and pair corresponding patch positions in
  images separated by `--image_gap` (5 in the main run) within each batch.
  Batches can span patient boundaries.
- **FS.** After FLA, `gap` ranks patch-feature rows by the mean across
  channels and `gmp` ranks them by the maximum. For a nonempty input with
  `N` rows, each ranking selects `k = max(1, int(N * fs_keep_ratio))`.
  `both` takes the union of those indices and removes duplicates. The
  final count depends on the overlap between rankings and can exceed
  `k`. The main run applies `fs_keep_ratio=0.5` to each ranking.
  `none` passes through all rows.

## Single experiment


Run this command from the repository root for fold 1 of the main configuration. Set `--gpu` to your CUDA device index.

```bash
python3 main.py \
  --gpu 1 \
  --seed 101 \
  --log_group daad_ctca_cv \
  --log_project CTCA \
  --results_path ./results \
  --run_name main_seed101 \
  net \
  -b resnet18 \
  -le layer2 \
  -le layer3 \
  --pretrain_embed_dimension 256 \
  --target_embed_dimension 256 \
  --patchsize 3 \
  --patchstride 2 \
  --meta_epochs 10 \
  --embedding_size 64 \
  --gan_epochs 1 \
  --noise_std 0.025 \
  --dsc_hidden 512 \
  --dsc_layers 2 \
  --dsc_margin .5 \
  --pre_proj 1 \
  --true_fla 5 \
  --false_fla 5 \
  --fs_mode both \
  --fs_keep_ratio 0.5 \
  --image_gap 5 \
  dataset \
  --cv_fold 1 \
  --cv_num_folds 4 \
  --real_aug 1 \
  --fake_aug 1 \
  --batch_size 1024 \
  --resize 48 \
  --imagesize 36 \
  --rotate_degrees 30 \
  --translate 0.2 \
  --brightness 0.2 \
  --scale 0.2 \
  --contrast 0.2 \
  --hflip 0.5 \
  --vflip 0.5 \
  CTCA ./CTCA_8
```

## Four-fold experiments

For the main configuration alone, repeat the single-run command with
`--cv_fold` set to 1, 2, 3, and 4. The run directory includes the fold number.

To run the full experiment suite across all four folds, use the launcher
from the repository root. It includes the main setting, module ablations,
FS mode and ratio comparisons, image-gap sensitivity, and backbone
comparisons. It uses seed 101 and skips a run when its
`evaluation_results.txt` already exists.

```bash
bash run_cv_experiments.sh

# Optional overrides
GPU=0 DATA_PATH="./CTCA_8" RESULTS_PATH="./results" bash run_cv_experiments.sh
```

The launcher starts a background job and writes progress to
`continuous6.log` and individual run output to
`output6_<experiment>_fold<fold>_seed<seed>.log`.

## Patient-level evaluation and outputs

The cross-section score is the maximum patch-level discriminator score.
For each patient, `evaluate_patient_level.py` computes the percentage of
cross-sections whose score strictly exceeds the anomaly threshold
`tau = 0.5`. It uses those patient scores to compute AUROC, trapezoidal
AUPRC, and average precision separately for each fold.

The persistent report for the single-run example is:

```text
results/CTCA/daad_ctca_cv/main_seed101_CVfold1of4_ILA1_truefla5_fakefla5_FSboth/evaluation_results.txt
```

The report includes patient-level metrics, test throughput and timing, and
group-wise abnormal-ratio statistics. The evaluator reads transient
`*_scores.xlsx` files under `models/0/savefile/excel/`. After successful
evaluation, the pipeline removes the model directory, including temporary
score sheets, checkpoints, TensorBoard logs, and training-loss artifacts.
The launcher produces one report per run and fold.

## Code lineage and licenses

`simplenet.py`, `SimpleNet`, and `MVTecDataset` are compatibility names
inherited from the original SimpleNet execution structure.

| Files | Origin and role |
| --- | --- |
| `simplenet.py` | Extends SimpleNet's feature extraction, patch handling, adapter, discriminator, and training loop with FLA, FS, and CTCA evaluation integration. |
| `main.py`, `datasets/mvtec.py` | Adapt SimpleNet's CLI and dataset interface for CTCA loading, ILA, and the normal-only folds. |
| `backbones.py`, `resnet.py`, `common.py`, `metrics.py`, `utils.py` | Reuse or adapt SimpleNet's backbone, feature processing, metric, and runtime utilities. `resnet.py` is identical to the inspected upstream SimpleNet file. |
| `evaluate_patient_level.py`, `run_cv_experiments.sh` | DAAD-CTCA patient-level reporting and experiment orchestration. |

The [MIT license](LICENSE) preserves the DAAD and SimpleNet copyright
notices. The code also retains attribution for PatchCore routines inherited
through SimpleNet. The upstream [Apache 2.0 license](third_party/patchcore/LICENSE)
and [notice](third_party/patchcore/NOTICE) accompany those portions.

- [SimpleNet source](https://github.com/DonaldRR/SimpleNet)
- [SimpleNet paper](https://openaccess.thecvf.com/content/CVPR2023/papers/Liu_SimpleNet_A_Simple_Network_for_Image_Anomaly_Detection_and_Localization_CVPR_2023_paper.pdf)
- [PatchCore source](https://github.com/amazon-science/patchcore-inspection)

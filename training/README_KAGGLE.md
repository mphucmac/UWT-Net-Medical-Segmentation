# UWT-Net training notebook on Kaggle

Use [Kaggle_UWTNet.ipynb](Kaggle_UWTNet.ipynb) to train one dataset and one split at a time. The default experiment is CVC-ClinicDB with the mid model, two wavelet levels, batch size 8, and 400 epochs. GlaS is also supported.

For showing predictions with an existing checkpoint, use [the GlaS demo guide](README_GLAS_DEMO.md).

## Required files

| File | Purpose |
| --- | --- |
| [Kaggle_UWTNet.ipynb](Kaggle_UWTNet.ipynb) | Training notebook to import into Kaggle. |
| [kaggle_upload.zip](kaggle_upload.zip) | Training code and prepared image/mask pairs. |

The training bundle contains **612 CVC pairs** and **165 GlaS pairs**. Its files are under `uwt-net/`, including `kaggle_bundle.json`, source code, and `inputs/`. The notebook locates the marker recursively.

Use `kaggle_upload.zip` for this training notebook. The separate `glas_demo_bundle.zip` contains only demo samples and a reference checkpoint.

## Set up Kaggle

1. Create a **private Kaggle Dataset** from `kaggle_upload.zip`. Confirm that the extracted files include `uwt-net/kaggle_bundle.json`.
2. Import `Kaggle_UWTNet.ipynb` into a Kaggle notebook.
3. Add your uploaded Dataset as a notebook input.
4. Enable an available **GPU accelerator** and enable **Internet** for dependency installation.
5. Run the initial setup and dependency cells in order.

The notebook expects one attached training-bundle marker. If it reports multiple bundles, remove duplicate training Dataset inputs.

Project code and output are written under `/kaggle/working/uwt-net`. Dependencies are installed into its `vendor/` directory. Training runs in a separate Python process with that directory on its import path. The notebook supports Python 3.10 through 3.13 and retains Kaggle's CUDA PyTorch installation.

## Choose the experiment

In **Choose the experiment**, start with:

```python
DATASET = "cvc"
SPLIT_SEED = 2981
USE_AMP = True
OFFLOAD_ACTIVATIONS = False
SESSION_MINUTES = 600
TOTAL_EPOCHS = 400
```

| Setting | Meaning |
| --- | --- |
| `DATASET` | `"cvc"` uses 256 × 256 inputs; `"glas"` uses 512 × 512. |
| `SPLIT_SEED` | Selects the random 80/20 train/validation split. |
| `USE_AMP` | Enables FP16 mixed precision with FP32 loss computation. |
| `OFFLOAD_ACTIVATIONS` | Moves saved training activations to CPU memory to reduce GPU memory use. This adds transfers and may slow training. |
| `SESSION_MINUTES` | Time budget for the continuation training process; stopping happens at an epoch boundary. |
| `TOTAL_EPOCHS` | Full experiment length and learning-rate schedule. Keep it unchanged when resuming. |

To train GlaS, change only `DATASET = "glas"` if the other defaults match your intended experiment.

Leave `RESTORE_RUN = None` for a new experiment.

## Run a timed first epoch

Run **Live training output**. For a new run, this trains one full epoch using the intended 400-epoch learning-rate schedule, saves a checkpoint, and prints an estimated remaining duration.

The display updates with recent batch progress. After each epoch, read the validation scores and epoch duration. Complete console output is saved in a log under `/kaggle/working/uwt-net`.

If a saved checkpoint already exists, this cell reports its progress without advancing training. Repeating the timed-epoch cell does not launch the remaining 399 epochs.

## Continue training

Run **Continue the selected run** when ready.

The cell resumes the saved run, then trains until all epochs finish or its session budget is reached. The timer for this process excludes earlier setup and the timed first epoch. Leave enough platform session time for another epoch and saving outputs; lower `SESSION_MINUTES` when needed.

For the default CVC AMP experiment, the run directory is:

```text
/kaggle/working/uwt-net/outputs/cvc_amp/cvc_mid_w2_split2981_init1029/
```

Mode names change to `fp32`, `amp_offload`, or `fp32_offload` when you change precision/offloading settings.

| Saved file | Purpose |
| --- | --- |
| `model.pth` | Best validation model so far; use this for inference. |
| `last.pth` | Latest completed epoch, including optimizer, scheduler, random states, and AMP scaler when enabled. |
| `config.yml` | Experiment settings. |
| `manifest.json` | Split IDs and dataset hashes. |
| `log.csv` | Epoch history. |
| `environment.json` | Environment and source information. |
| `status.json` | Progress when stopping before the full experiment finishes. |
| `metrics.json` | Final best-model evaluation after all requested epochs finish. |

A partial run can already have a usable `model.pth`. Its presence does not mean all 400 epochs have finished.

## Save and download checkpoints

1. When training stops at an epoch boundary, run **Save or download the run**.
2. Download the generated ZIP using the displayed link.
3. Also use Kaggle's version/output controls to preserve the run if you plan to resume in another session.

The download ZIP contains the selected run folder and its console log. Files in a live session's `/kaggle/working` directory need to be persisted before that session is lost.

## Resume in a later session

1. Attach the original training Dataset again.
2. Attach the saved notebook outputs, or upload the downloaded checkpoint ZIP as another private Dataset.
3. Rerun setup and dependency installation.
4. Choose the **same dataset, split seed, AMP setting, offloading setting, and total epoch count**.
5. Set `RESTORE_RUN` to the attached folder containing `last.pth`, `model.pth`, `config.yml`, and `manifest.json`.
6. Run the restore cell before the training cells, then continue training.

For example, if you uploaded the downloaded run ZIP as a Dataset:

```python
RESTORE_RUN = Path(
    "/kaggle/input/YOUR-CHECKPOINT-DATASET/"
    "cvc_mid_w2_split2981_init1029"
)
```

Replace the Dataset name and use the actual path shown in Kaggle's input file browser. Saved full notebook outputs may instead have an additional `uwt-net/outputs/cvc_amp/` path before the run folder.

The restore cell copies the run into the new working directory. It rejects an already populated destination, so do not run it again after a successful restore in the same session.

Interrupted epochs are repeated from the last completed checkpoint. Use the same training bundle when resuming; the Kaggle runner differs from the root local runner, and source/configuration/data consistency is checked.

## Memory and runtime

- If the first epoch runs out of GPU memory, set `OFFLOAD_ACTIVATIONS = True` and rerun from the experiment settings. This selects a separate output directory.
- Keep batch size 8 and the intended input resolution when comparing experiments.
- Changing AMP or offloading creates a different experiment mode; do not treat it as resuming the previous mode.
- The notebook uses one GPU. A second GPU is not used automatically.
- GPU types, session limits, and quotas vary. Use the measured epoch time to decide how much training fits in a session.

## Comparing experiments

Repeat separate runs with split seeds `2981`, `6142`, and `1187` to collect three-run statistics. These seeds are inferred from U-KAN; equality to the UWT-Net authors' splits is unverified.

AMP changes the precision of the released FP32 training code. The Kaggle bundle also uses newer augmentation dependencies, whose random draws can differ from the local historical stack. Prepared-file conversion and filename-to-split mapping have unresolved differences from the authors' data. Treat these runs as an approximate reproduction, not a guarantee of matching the paper's numbers.

Local checks covered the runner, AMP updates, and checkpoint resume behavior. Actual hosted Kaggle execution and speed remain unverified.

Official references: [Kaggle notebooks](https://www.kaggle.com/docs/notebooks), [GPU usage](https://www.kaggle.com/docs/efficient-gpu-usage), and [Datasets](https://www.kaggle.com/docs/datasets).

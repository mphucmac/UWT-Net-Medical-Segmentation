# GlaS demo on Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mphucmac/UWT-Net-Medical-Segmentation/blob/main/demo/GlaS_Result_Demo.ipynb)

Use this notebook to show a GlaS image, run UWT-Net segmentation, and record your screen. It loads an existing trained checkpoint; it does not train a model.

## Files to download

| File | Purpose |
| --- | --- |
| [GlaS_Result_Demo.ipynb](GlaS_Result_Demo.ipynb) | Notebook to upload to Colab. |
| [glas_demo_bundle.zip](glas_demo_bundle.zip) | Checkpoint, model code, and sample images/masks. |

The bundle includes `glas_UWTNet/model.pth` and its `config.yml`. This is a **GlaS checkpoint**, using the mid model, two wavelet levels, and **512 × 512** inputs. Eight GlaS image/mask pairs are included. Eight CVC pairs are also included for future use, but no CVC checkpoint is supplied.

## Run on Colab

1. Click **[Open in Colab](https://colab.research.google.com/github/mphucmac/UWT-Net-Medical-Segmentation/blob/main/demo/GlaS_Result_Demo.ipynb)** (or open [Google Colab](https://colab.research.google.com/) and upload `GlaS_Result_Demo.ipynb`).
2. Choose **Runtime → Change runtime type**, select a **GPU**, and connect to the runtime.
3. Run the first code cell — it automatically downloads `glas_demo_bundle.zip` from [GitHub Release `v1.0.0`](https://github.com/mphucmac/UWT-Net-Medical-Segmentation/releases/tag/v1.0.0) (with a manual upload fallback if offline).
4. Continue running the setup, checkpoint, and image-selection cells in order.
5. Run **Show an input image**, then **Run segmentation**.

The setup extracts the bundle into `/content/glas-demo`. Google Drive mounting is not needed. Missing PyWavelets, PyYAML, or tifffile packages are installed inside that demo folder. Colab's existing PyTorch, NumPy, and OpenCV are retained.

The default settings already select the GlaS checkpoint and its images:

```python
CHECKPOINT = None
CONFIG_PATH = None
DATA_ROOT = None
CUSTOM_IMAGE = None
CUSTOM_MASK = None
DEVICE = "auto" if IS_COLAB else "cpu"
THRESHOLD = 0.5
```

On Colab, `DEVICE="auto"` uses CUDA when available and otherwise uses CPU. CPU inference can take around a minute per GlaS image on the shared machine used for local checks; runtime elsewhere will differ.

## Record your demonstration

Finish setup before starting your screen recording.

1. In **Show an input image**, leave `IMAGE_INDEX = 0` and run the cell.
2. Show the image and identify the task as GlaS gland segmentation.
3. Run **Run segmentation**.
4. Explain the four panels: input, ground truth, predicted mask, and prediction overlay.
5. Change `IMAGE_INDEX` to `1`, `2`, and so on, then rerun **both** the image cell and segmentation cell for another example.

With the supplied bundle, valid image indices are `0` through `7`. A green region in the overlay marks predicted foreground. Ground truth is used only for comparison and scoring; it is not passed into the model.

The displayed Dice and IoU describe that single image at model resolution. The sample images have unverified training/validation membership, so these values are not an independent test-set result or a reproduction of the paper's reported score.

## Choose a specific image

To use a particular bundled GlaS image, set these values in the checkpoint/configuration cell:

```python
CUSTOM_IMAGE = SOURCE / "inputs/glas/images/testA_1.png"
CUSTOM_MASK = SOURCE / "inputs/glas/masks/0/testA_1.png"
```

Rerun the configuration and image-selection cells, then use `IMAGE_INDEX = 0`. For an image without a reference mask, set `CUSTOM_MASK = None`.

## Optional file export

For screen recording, leave these options unchanged:

```python
SAVE_IMAGE_RESULTS = False
EXPORT_VIDEO = False
```

Set `SAVE_IMAGE_RESULTS = True` to save the current prediction mask, probability array, presentation PNG, and JSON report. Set `EXPORT_VIDEO = True` only if you also want a still-image presentation MP4; it runs inference on all selected examples.

Exports are written under `/content/glas-demo/outputs/demo/glas/<checkpoint-hash>/` on Colab. Download wanted files before the runtime is reset.

## Run locally instead

1. Open the project or extract the demo bundle into a folder.
2. Activate the existing environment with `conda activate uffm`.
3. Open `GlaS_Result_Demo.ipynb` and select the **uffm** Python kernel.
4. Keep the notebook's working directory at the project or extracted bundle folder.
5. Run the cells in order. Local inference defaults to CPU; use `DEVICE = "cuda"` for GPU inference when appropriate.

## Common problems

| Problem | Action |
| --- | --- |
| Upload prompt appears again after reconnecting | Upload the bundle again if Colab created a new runtime. |
| `glas_demo_bundle.json` is missing | Upload `glas_demo_bundle.zip` when the first cell prompts for it. |
| Model or helper file is missing | Rerun the first setup cell before the import and checkpoint cells. |
| CUDA is unavailable | Select a GPU runtime and rerun setup, or keep automatic CPU fallback. |
| `IMAGE_INDEX` is out of range | Use an index from `0` to `len(selected) - 1`. |
| Checkpoint loading fails | Keep the matching `model.pth` and `config.yml` together; use the supplied GlaS pair for this demo. |

The GlaS inference flow passed local checks. Colab upload/extraction was checked with a local simulation; execution inside a hosted Colab runtime remains unverified.

See [Colab's documentation](https://research.google.com/colaboratory/faq.html) for notebook upload and runtime controls.

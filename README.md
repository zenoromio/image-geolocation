# StreetCLIP occlusion & counterfactual analysis

Runs [StreetCLIP](https://huggingface.co/geolocal/StreetCLIP) zero-shot country classification on a folder of street-view images and, for each image, computes:

- **prediction & confidence**: top country out of 193 candidates
- **Gini**: how concentrated the occlusion heatmap is (7×7 grid); high = the decision relies on a few regions
- **CF-k**: how many of the most important patches must be greyed out before the prediction changes

## 1. Setup

Requires [conda](https://docs.conda.io/en/latest/miniconda.html) (Miniconda or Anaconda).

```bash
git clone https://github.com/zenoromio/image-geolocation stclip
cd stclip
conda env create -f environment.yml
conda activate stclip
```

The same environment works on macOS (Apple Silicon GPU via MPS) and Linux (NVIDIA GPU via CUDA). Without a GPU it falls back to CPU, which works but is much slower.

## 2. Folder layout

```
stclip/
├── run_experiments.py         ← main experiment (whole dataset)
├── occlusion.py               ← single-image occlusion heatmap
├── counterfactual.py          ← single-image counterfactual analysis
├── create_dataset.py          ← how the dataset was sampled
├── download_streetview.py     ← downloads the exact dataset
├── dataset_coordinates.csv    ← locations and headings of all images
├── environment.yml
├── images/                    ← your dataset (not included)
│   ├── Chile/
│   │   ├── img001.jpg
│   │   └── ...
│   ├── South_Africa/
│   └── ...
├── demo_images/               ← small demo set (3 countries, same layout as images/)
├── progress/                  ← created automatically
├── results/                   ← created automatically
└── hf_cache/                  ← model weights, downloaded automatically
```

**Dataset format:** one subfolder per country inside `images/`, containing `.jpg`, `.jpeg` or `.png` files. The folder name is the ground-truth label and must match a country name in `choices` in `run_experiments.py`; underscores are treated as spaces (`South_Africa` → `South Africa`). The script prints a warning for any folder name it does not recognise.

## 3. Dataset

### Download the exact dataset used in our experiments

`dataset_coordinates.csv` lists the location (`lat`, `lon`) and camera direction (`heading`) of every image in our dataset: 500 images for each of 50 countries. To download the same images:

```bash
python download_streetview.py dataset_coordinates.csv --out streetview_dataset_fixed --size 336x336
```

This requires a Google Maps Platform API key with the **Street View Static API** enabled. Set it as an environment variable before running the script:

```bash
export STREETVIEW_API_KEY="your-key-here"
```

The script is safe to interrupt: rerun the same command and it continues where it stopped thanks to a checkpoint system.

The images are saved in `streetview_dataset_fixed/images/<Country>/`. Move that folder into the project so `run_experiments.py` finds it:

```bash
mv streetview_dataset_fixed/images images
```

> **Note:** Google regularly replaces Street View imagery. A location may now show a newer panorama than the one we used, so a download made today can differ slightly from our dataset. The capture date in `download_log.csv` shows which panorama you received.

### How the dataset was sampled

`create_dataset.py` shows how the locations were chosen: for each country, random points are sampled uniformly inside the country borders (Natural Earth polygons), points without nearby Street View coverage are rejected, and each image gets a random camera heading. You do not need to run it to reproduce our results; it is included to document the sampling procedure. Running it again produces a *different* random dataset.

### Quick start with demo images

To try the pipeline without an API key or downloading the full dataset, the repository includes a small set of demo images from three countries in `demo_images/` (<Country A>, <Country B>, <Country C>). Run the experiments on them with:

```bash
python run_experiments.py --images demo_images --run demo
```

This runs in a few minutes and writes its outputs to `results/results_demo.csv` and `progress/progress_demo.json`, so it does not overwrite results from the full dataset.

## 4. Run

```bash
conda activate stclip
python run_experiments.py --images images --run run1
```

| Argument | Default | Meaning |
| --- | --- | --- |
| `--images` | `images` | folder with one subfolder per country |
| `--run` | *(empty)* | name of the run; used as suffix for its progress/results files, so several runs can coexist |

On the first run the model is downloaded into `hf_cache/` inside the project folder; later runs reuse it.

The first output line shows which device is used: `Loading model on cuda...`, `mps...` or `cpu...`.

## 5. Single-image analysis

To inspect one image in detail instead of running the whole dataset, use the two standalone scripts. Both load the same model (and reuse the cache in `hf_cache/`).

### Occlusion heatmap

```bash
python occlusion.py
```

Splits the image into a 7×7 grid and greys out each of the 49 patches one at a time. For each patch it records how much the confidence of the predicted country drops:

- **positive value** → the patch supports the prediction (hiding it lowers confidence)
- **negative value** → hiding the patch *raises* confidence

The output is the heatmap overlaid on the image, with the score of each patch.

### Counterfactual analysis

```bash
python counterfactual.py
```

Greys out patches one at a time, most important first (ranked by the occlusion heatmap), until the predicted country changes. It reports **k**, the number of patches that had to be removed. A small k means the prediction depends on a few regions; k = 49 means the prediction never changed.


## 6. Output

| File | Content |
| --- | --- |
| `results/results_<run>.csv` | One row per image: `image`, `truth`, `predicted`, `correct`, `confidence`, `gini`, `cf_k`, `importance` (the 49 occlusion values, row by row) |
| `results/summary_table_<run>.csv` | Per-country totals: accuracy, mean Gini, mean CF-k, mean confidence |
| `progress/progress_<run>.json` | List of images already processed |

Without `--run`, the files are named without suffix (`results.csv`, `summary_table.csv`, `progress.json`).

### Resuming

Results are written after every image. If the run is interrupted, rerun the same command (same `--images` and `--run`): images listed in `progress/progress_<run>.json` are skipped.

To start a run from scratch, delete `progress/progress_<run>.json` and `results/results_<run>.csv`.
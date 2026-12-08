# APS360-2026-Multi-Object-Tracking-Project

Multi-object tracking of pedestrians (APS360, University of Toronto). The model: a fine-tuned YOLO11l finds the
people, and a transformer trained from scratch gives them IDs. The baseline: Faster R-CNN → DeepSORT.

## Setup

The project uses its own Python environment, `.venv` (Python 3.14, CUDA build of PyTorch). Create it once from the
project folder:

```
py -3.14 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m ipykernel install --user --name mot17-venv --display-name "MOT17 (.venv)"
```

VS Code uses `.venv` automatically, and the notebooks use the "MOT17 (.venv)" kernel. Models run on the GPU.

## Data

- **MOT17** (https://motchallenge.net/data/MOT17/): unzip so that `MOT17/MOT17/train/` and `MOT17/MOT17/test/` hold
  its folders.
- **MOT20-02**, the test video (https://motchallenge.net/data/MOT20/): unzip to `MOT20/MOT20/train/MOT20-02/`, then
  link it in once (PowerShell, from the project folder):

```
New-Item -ItemType Junction -Path MOT17\MOT17\train\MOT20-02-FRCNN -Target MOT20\MOT20\train\MOT20-02
```

Both datasets are git-ignored, and the code never changes them.

## Notebooks

In `MOT17/MOT17/`. Run them in this order (Restart kernel → Run all):

1. **`Exploratory data analysis.ipynb`**: cleans the ground truth and splits it by video (training: MOT17-02, 04, 05,
   09, 11; validation: MOT17-10; test: MOT20-02). Writes `outputs/data/` and `mot17_data.py`, the data code every
   notebook uses.
2. **`DeepSORT baseline.ipynb`**: Faster R-CNN → DeepSORT (43,979,158 weights), scored on validation and test.
   Results in `outputs/deepsort/`.
3. **`Detector.ipynb`**: fine-tunes YOLO11l with an Optuna search on validation. Saves
   `models/yolo11/yolo11l_mot17.pt` and its boxes in `outputs/detector/`.
4. **`Model.ipynb`**: the transformer ID stage, its Optuna search, and the comparison with the baseline. Results in
   `outputs/model/` and `outputs/summary/` (tables and tracking videos).
5. **`Report metrics.ipynb`**: the report's three metrics for the baseline and the model: MODA (Multiple Object
   Detection Accuracy), IDF1 (ID F1 score) and MOTA (Multiple Object Tracking Accuracy). Results in
   `outputs/summary/`.

A stopped run resumes from its last finished epoch when its notebook runs again.

```python
import mot17_data
train_pairs = mot17_data.MOT17FramePairs("train")      # or MOT17Frames for single frames
train_loader = mot17_data.make_loader(train_pairs, shuffle=True, batch_size=4)
```

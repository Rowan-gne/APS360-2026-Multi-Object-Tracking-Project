# APS360-2026-Multi-Object-Tracking-Project

Deep learning model for multi-object tracking (MOT) on the MOT17 dataset (APS360, University of Toronto). Baseline: DeepSORT.

## Setup

The project uses its own Python environment, `.venv` (Python 3.14, CUDA build of PyTorch). Create it once from the project folder:

```
py -3.14 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m ipykernel install --user --name mot17-venv --display-name "MOT17 (.venv)"
```

VS Code uses `.venv` automatically (`.vscode/settings.json`), and the notebooks use the "MOT17 (.venv)" kernel.
In a terminal outside VS Code, run `.venv\Scripts\activate` first, so `python` and `pip` are the project's.
Models run on the GPU by default.

## Where to put the MOT17 data

Download MOT17 from https://motchallenge.net/data/MOT17/ and unzip it so the folders sit here:

```
APS360-2026-Multi-Object-Tracking-Project/
  MOT17/MOT17/
    Exploratory data analysis.ipynb
    train/MOT17-02-FRCNN/ ...   (21 folders: 7 videos x 3 detector copies)
    test/MOT17-01-FRCNN/ ...    (21 folders)
```

The data (about 5.7 GB) is git-ignored and is never modified by the code.

The test video, **MOT20-02**, comes from MOT20 (https://motchallenge.net/data/MOT20/): unzip it to
`MOT20/MOT20/train/MOT20-02/` in the project folder, then link it into the MOT17 training folder once (PowerShell, from
the project folder), so every notebook reads it like the MOT17 videos:

```
New-Item -ItemType Junction -Path MOT17\MOT17\train\MOT20-02-FRCNN -Target MOT20\MOT20\train\MOT20-02
```

MOT20 is git-ignored too.

## Notebooks (in `MOT17/MOT17/`, run in this order with Restart kernel -> Run all)

1. **`Exploratory data analysis.ipynb`**: cleans the ground truth (pedestrians with `class = 1`, `use = 1`), shows
   statistics before and after cleaning, splits by whole video (train = MOT17-02, 04, 05, 09, 11; val = MOT17-10;
   test = MOT20-02, from MOT20, which no model or search has seen), computes the training pixel mean/std, and shows one sample exactly as a model receives it.
   It writes `outputs/data/` (`videos.csv`, `frames.csv`, `boxes.csv`, `pixel_stats.json`, `stats_before_after.csv`,
   `sample_item.pt`) and `mot17_data.py`, the shared code every notebook uses to load frames (resized to 1920 x 1088,
   normalized), convert boxes and build the PyTorch datasets. Edit `mot17_data.py` in the notebook's section 0, not by hand.
2. **`DeepSORT baseline.ipynb`**: Faster R-CNN → DeepSORT. Our own Faster R-CNN (torchvision ResNet-50-FPN, COCO
   weights) detects people in each frame, DeepSORT tracks them, and TrackEval scores MOT17-10 and MOT20-02. It runs
   end to end every time (about 3 minutes on the GPU). Results in `outputs/deepsort/`: `results.csv` (scores and
   speed), the tracker files, the detector's boxes (`detections/`) and the figures. Section 8 runs DeepSORT on the
   ground-truth boxes, for the report's identification metric (`trackers/DeepSORT_on_ground_truth/`).
3. **`Detector.ipynb`**: fine-tunes Ultralytics YOLO11l (COCO weights, `models/yolo11/yolo11l.pt`) on the training
   videos to find people. It gives boxes only: YOLO's tracker and IDs are never used. Optuna tunes the learning rate,
   frozen layers and image size on MOT17-10 (mAP@0.5); each trial keeps its best epoch and stops after 5 epochs with
   no gain. It writes the final weights `models/yolo11/yolo11l_mot17.pt`
   (with `yolo11l_mot17.json`: settings and scores) and the boxes of MOT17-10 and MOT20-02 to
   `outputs/detector/detections/`. Results in `outputs/detector/`.
4. **`Model.ipynb`**: Rowan's model, version 3. It reads the YOLO boxes and gives each person an ID with its own
   transformer (crop → 16 × 16 patch tokens + the box's position → 4 transformer layers → vector), trained from scratch
   and tuned with Optuna on MOT17-10 (IDF1: how long each person keeps one ID). The tracker remembers each person for
   10 frames after it last saw them, and the transformer trains on pairs of frames up to 10 apart. It compares the result with the DeepSORT baseline, versions 1 and 2, and
   the overlap rule on the same YOLO boxes. M.10 shows the final model's sample images (four MOT20-02 frames in three
   2 × 2 grids: original, object detection, object identification) and its training, validation and testing loss per
   epoch; these are the notebook's only graphs. It ends with every trial's validation IDF1 per epoch (M.11, a table) and a check of what each part of
   the transformer adds on the validation video (M.12: box position, image, each layer). M.13 gathers the results in
   one folder, `outputs/summary/`: `model_metrics.csv` (every number for your model), `baseline_comparison.csv` (every
   tracker against the baseline, both videos) and `video/` (trackers frame by frame, each with a per-frame table:
   your best tracker on both videos, and on the test video also the DeepSORT baseline, the overlap rule and your
   first iteration). M.14 adds your best model's videos of 3 training videos (MOT17-02, 09, 11: ID switches marked)
   and 4 MOT17 test-set videos (MOT17-01, 07, 08, 14: no ground truth, so IDs only), running YOLO on them first.
   M.16 runs your transformer on the ground-truth boxes, for the report's identification metric
   (`trackers/best_on_ground_truth/`). **Off-the-shelf ID encoder:** set `ID_ENCODER = "clipreid"` in M.0 and run
   it again (CLIP-ReID ViT-B/16, needs `models/clipreid/ViT-CLIP-ReID_MSMT17.pth`); the detector is not retrained.
   Results in `outputs/model/<encoder>/`.
5. **`Report metrics.ipynb`**: the final report's three metrics, measured by the same code (TrackEval, MOT17's rules)
   for the baseline and the model. It runs no model: it reads the other notebooks' boxes and tracker files.
   * **Object detection: MODA** (Multiple Object Detection Accuracy), Faster R-CNN's boxes vs YOLO11's.
   * **Object identification: IDF1** (ID F1 score), DeepSORT vs your transformer, both given the same ground-truth
     boxes (baseline section 8 and M.16).
   * **Total: MOTA** (Multiple Object Tracking Accuracy), Faster R-CNN → DeepSORT vs YOLO11 → transformer.

   Results in `outputs/summary/report_metrics.csv` and `report_metrics.png`.

**Stopping and resuming (both searches):** stop the kernel, or shut the PC down, at any time. Run the notebook again
(Restart kernel → Run all): finished runs are read back, a run stopped part-way continues from its last finished
epoch, and the search continues where it stopped. Only the epoch in progress is lost. To end a search early, set
`SEARCH_STOPPED = True` in its first cell and run again.

The code was simplified on 2026-12-04. The earlier code (and the outputs it no longer writes) is kept in
`outputs/archive/before_simplification_2026-12-04/`.

On 2026-12-05 the from-scratch CNN detector was replaced by YOLO11, and the ID stage became a transformer trained from scratch
(CLIP-ReID stays as the off-the-shelf option). The CNN version of `Model.ipynb` (fixed, never trained) is in
`outputs/archive/cnn_detector_fixed_2026-12-05/`; the code before its fixes is in
`outputs/archive/before_fixes_2026-12-05/`; the 2026-12-01 run's outputs are in
`outputs/archive/model_v2_clipreid_2026-12-01/`.

Later on 2026-12-05 the ID search changed its score from MOTA to IDF1, and the tracker's memory went from 1 frame to 10
(the training pairs too, through `max_gap` in `mot17_data.py`). The first search, scored by MOTA, is in
`outputs/archive/model_v3_mota_search_2026-12-05/`.

```python
import mot17_data
train_pairs = mot17_data.MOT17FramePairs("train")      # or MOT17Frames for single frames
train_loader = mot17_data.make_loader(train_pairs, shuffle=True, batch_size=4)
```

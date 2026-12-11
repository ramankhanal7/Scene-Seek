# Scene Seek

Search sample videos with a text description, compare our final model (frozen CLIP plus a learned temporal correction) with plain CLIP and the status-report model, and play matching moments.

Install **Python 3.12**, **Git**, and **FFmpeg** (`ffmpeg` and `ffprobe` on PATH). From the cloned repo, run:

```sh
python3.12 run.py
```

Open **http://127.0.0.1:8765**. On Windows, use `py -3.12 run.py`.

First run installs dependencies and downloads 128 sample videos and the pretrained CLIP encoder. The included v2 model is ready to use without training or evaluation.

Later runs reuse the downloaded files. Add `--skip-install` to skip dependency installation. To train the optional status-report comparison models, run `python3.12 run.py --retrain`.

The demo compares these methods:
- **Our model (temporal, CLIP-only):** frozen CLIP similarity plus a learned correction from query-conditioned dilated convolutions over neighbouring 2 s segments. It uses CLIP features only, no SlowFast. The shipped checkpoint is `residual_bce`, seed 18: the best temporal CLIP-only model by excess-mass mAP on the select split.
- **Frozen CLIP.**
- **The status-report temporal model, when its local checkpoint is available.**

Our model is shipped with the repository in `assets/demo_v2/` (a 1.7 MB checkpoint plus `demo_model.json` with its decoder settings), so a fresh clone needs no 8 GB feature download and no v2 training. If the shipped checkpoint is missing, the demo prints a warning and still offers CLIP and any available status-report model.

Decoding:
- The default is excess-mass intervals. Threshold-and-merge and fixed windows are also offered.
- For our model and CLIP, the decoder settings were tuned on the select split.
- The status-report model has no tuned settings of its own. It borrows k from the v2 pilot heads and uses its original threshold (0.5) and 14 s window.

To rebuild the shipped model from the full pipeline ([CHANGES_V2.md](CHANGES_V2.md)), run `scripts/train_v2.py` and then `python scripts/select_demo_model.py`.

FFmpeg must be on PATH for setup. If the optional `static-ffmpeg` package is installed in `.venv`, the demo uses its bundled binaries when FFmpeg is missing.

Export: **Export MP4** in the Reel view joins the shots into one MP4 (640×360 for the sample videos) in `data/exports/`, which keeps the 10 newest exports. A reel can have up to 30 shots and 5 minutes. On a Windows 11 test machine, a 60-second, 6-shot reel exported in 6.4 s of FFmpeg time (7.1 s from request to finished file).

Your own videos: put your own videos in `data/my_videos/` and restart the demo. MP4, MOV, M4V, MKV and WebM files up to 10 minutes are converted once to a browser-safe MP4 (in `data/my_videos/.converted/`) and appear first in the video picker with a **Your video** badge. You can also upload one (up to 300 MB) with **Add your video** in the picker. Your videos are outside the dataset the model was evaluated on.

## Held-out evaluation

See [EVALUATION.md](EVALUATION.md) to retrain with separate training, validation, and held-out test source videos and generate the comparison table. The evaluation includes trivial baselines, frozen CLIP, and both learned heads; saved per-query results make failures inspectable.

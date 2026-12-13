# Scene Seek

Search sample videos with a text description, compare our final model (frozen CLIP plus a learned temporal correction) with plain CLIP and the status-report model, and play matching moments. Collect moments into a reel, or write several descriptions and have the reel assembled across videos, then export it as one MP4.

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

## Using Scene Seek

The page has two views, **Search** and **Reel**, switched in the header.

**Search.**
- **Change video** opens a grid of every video. Your own videos come first, then the 49 **Held-out** clips (never used to train or tune the model), then the other samples. Filter by name or description, or tick **Held-out only**. With no videos at all, the app starts empty: choose **Change video**, then **Add your video**.
- Describe a moment and press Enter. On a held-out clip, the **Try** chip runs its annotated query. The first search on a video indexes it once: under a second per minute of video on an Apple M4 (CPU only), and about 25 s per minute on the Windows 11 test machine. Later searches take well under a second.
- The relevance curve shows where the description matches, relative to the rest of the video, with the top 3 matches as numbered bands. On a held-out clip searched with its annotated query, a bar above the curve shows the annotated moment.
- Each match has **Play**, **Loop**, **+ Add to reel** and a download button. Select a match to trim it: drag its handles on the timeline or use the Start and End fields (0.5 s steps). **Reset** restores the model's range.
- **Advanced** holds the interval method (excess-mass by default) and **Compare methods**, which shows our model, CLIP and the old model side by side.

**Reel.**
- Shots stay in the order you add them. Reorder by dragging a shot's handle or with the arrow buttons, trim with the Start and End fields, remove a shot, or **Open in Search** to trim it on the timeline. **Clear reel** and removals can be undone. The reel is saved in your browser, so it survives a reload.
- The preview plays the shots in order. The scrubber spans the whole reel, and Space plays or pauses. The preview is approximate; the export is frame-accurate.

**Build from script and Swap.**
- In the Reel view, open **Build from script** and write up to 12 descriptions, one per line. Scene Seek finds one shot per line, in that order.
- **Sources:** the current video, or the videos ticked **Use as source** in the picker (**Choose videos…**, up to 12; at most 60 searches per script).
- **Options:** **Avoid repeats** (on by default) keeps shots from the same video from overlapping. **Target length** (15–120 s) shortens each shot to its most relevant stretch. **Append to reel** or **Replace reel**.
- Each script-built shot has **Swap**, which lists the other clips found for that line. Play one, then choose it to replace the shot.
- How it chooses between videos: CLIP's similarity to the line ranks the candidates, and our model sets each shot's start and end. On the 49 held-out clips this put the right video first for 61% of descriptions, against 2% by chance (`scripts/cross_video_v2.py`, `results/v2/cross_video.json`). So check the picks, and use Swap for the wrong ones.

**Export and single-clip download.**
- **Export MP4** in the Reel view joins the shots into one MP4, with **Cut** (the default) or **Fade through black** (0.25–1 s). It plays inline; **Download MP4** saves it through your browser as `scene-seek-reel-<date>-<time>.mp4`.
- The download button on a match or a reel shot saves just that clip as `scene-seek-clip-<date>-<time>.mp4`, using its trimmed range.
- **Where files go:** exports are written to `data/exports/`, which keeps the 10 newest.
- **Size:** the output is 640×360 for the sample videos, and up to 1280×720 when a reel includes a higher-resolution video of your own.
- **Limits:** up to 30 shots and 5:00 per reel, and each shot at least 0.5 s.
- **Measured time:** on a Windows 11 test machine, a 60-second, 6-shot reel exported in 6.4 s of FFmpeg time (7.1 s from request to finished file), and a 2:18 reel in about 25 s.

**Your own videos.**
- Put your own videos in `data/my_videos/` and restart the demo. MP4, MOV, M4V, MKV and WebM files up to 10 minutes are converted once to a browser-safe MP4 (in `data/my_videos/.converted/`). Files that can't be used are skipped with a warning in the terminal.
- You can also upload a video (up to 300 MB) with **Add your video** in the picker, or drop it onto the picker. It appears without a restart and stays after one.
- Your videos appear first in the picker with a **Your video** badge. They are outside the dataset the model was evaluated on.

Tests: `python -m unittest discover tests`. The export and server tests use FFmpeg and the sample videos when they are present, and skip those checks otherwise.

## Held-out evaluation

See [EVALUATION.md](EVALUATION.md) to retrain with separate training, validation, and held-out test source videos and generate the comparison table. The evaluation includes trivial baselines, frozen CLIP, and both learned heads; saved per-query results make failures inspectable.

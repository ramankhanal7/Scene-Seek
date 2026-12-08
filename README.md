# Scene Seek

Search sample videos with a text description, compare our temporal and context-free models with CLIP, and play matching moments.

Install **Python 3.12**, **Git**, and **FFmpeg** (`ffmpeg` and `ffprobe` on PATH). From the cloned repo, run:

```sh
python3.12 run.py
```

Open **http://127.0.0.1:8765**. On Windows, use `py -3.12 run.py`.

First run installs dependencies, downloads 128 sample videos and training labels, downloads the pretrained CLIP encoder, and trains our two models locally. Allow several minutes and about 3 GB of disk space. CLIP stays frozen; only our models are trained.

Later runs reuse downloaded data and trained models. Use `python3.12 run.py --retrain` to train again, or add `--skip-install` to skip dependency installation and run offline after setup. Downloaded data, weights and caches stay out of Git.

## Held-out evaluation

See [EVALUATION.md](EVALUATION.md) to retrain with separate training, validation, and held-out test source videos and generate the comparison table. The evaluation includes trivial baselines, frozen CLIP, and both learned heads; saved per-query results make failures inspectable.

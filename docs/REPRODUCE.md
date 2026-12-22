# Reproduce Pixel Notebook

[Overview](../README.md) · [Methods and results](EXPERIMENTS.md) · [Sources](SOURCES.md)

All commands below run from the repository root. Choose a fresh name for
each new run. The scripts normally refuse to replace an existing directory.
The names in this guide differ from the archived names on purpose.

## 1. Check the archive without training

```sh
git clone --recurse-submodules https://github.com/YarilaFox/pixel-notebook.git
cd pixel-notebook
python verify.py
```

The base check uses only Python 3.10+ and the saved JSON. It intersects correct
OCR readings across positions, checks both turns against the expected words,
scores the first seed's fraction predictions and checks means from the geometry
reports. It needs no GPU, network access after cloning, or model downloads.
It does not independently verify that the stored OCR readings match the pixels.

If you cloned without the submodule, run `git submodule update --init --recursive`.
A GitHub source ZIP omits the checkout of the upstream model and fonts.

## 2. Set up a Python environment

We used Windows x64, Python 3.13.5, an NVIDIA GeForce RTX 3060, PyTorch
2.11.0+cu128, NumPy 2.5.1, Pillow 11.3.0 and tesserocr 2.13.0.
The training scripts use CUDA; the dialogue trainer also checks for BF16.
For Windows PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.is_bf16_supported())"
```

On other platforms use the [PyTorch installer](https://pytorch.org/get-started/locally/)
for a compatible build. The two checks below work on CPU. The first needs
NumPy only, the second needs PyTorch. Neither requires Tesseract.

```sh
python verify.py --geometry
python verify.py --models
```

The geometry option reads the paired predictions for seed 123 and measures
rounding errors using integer arithmetic. The models option loads all 23
state dictionaries using `weights_only=True` and checks for non-finite values.
It does not run inference.

## 3. Fetch sketches and OCR resources

Skip this section for the fraction and geometry experiments. We used the
Windows tesserocr wheel; on systems without a binary wheel see the
[tesserocr installation notes](https://github.com/sirfz/tesserocr#installation).

```sh
python -m pip install --target .ocr_deps --no-deps --only-binary=:all: tesserocr==2.13.0
python prepare_ocr.py
python drawings.py
```

The Russian OCR file goes into `.ocr_deps/` after a SHA-256 check.
The five Quick, Draw! subsets go into `data/`. Neither cache is versioned.
OCR runs locally, without an answer list. To try the stored primer **without
retraining**, run:

```sh
python readback.py runs/primer runs/ocr_repeat --offsets 0
```

The reference center score is 286 exact matches out of 320. This command
uses CUDA for generation, then Tesseract for scoring. Dropping `--offsets 0`
also evaluates the two shifts. Use a different output name for another run.

## 4. Run the experiments

The following commands train new networks or evaluate them. Stages that
depend on an earlier model deliberately read a **specific archived checkpoint**,
not whichever experiment happened to run last. This makes comparisons
independent of changes in earlier training. The tables below identify those
inputs. The [methods](EXPERIMENTS.md) explain how each task is scored.

### 1. Captioning and position

```sh
python trial.py smoke_test --side 192 --batch 4 --steps 12 --benchmark
python trial.py new_primer --steps 1500
python readback.py runs/new_primer runs/new_ocr
python shifted.py shifted_repeat
python readback.py runs/shifted_repeat runs/shifted_repeat/ocr
python shifted_preview.py runs/shifted_repeat
```

The first command is a speed and memory check, not an accuracy run.
The primer trains on 64 x 64 pages. The shift experiment starts from
[the archived XS weights](../runs/primer/xs.pt) and stops at 2,200 steps
or its 115-second time limit. Check the actual step count in `results.json`.

### 2. Two-turn dialogue

```sh
python dialog.py dialog_repeat
python dialog_check.py dialog_repeat
python dialog_sheet.py dialog_repeat
```

Training stops at 2,400 updates or 135 seconds. The evaluation stores pixels,
readings and scores in `runs/dialog_repeat/test/`. The sheet script assembles
examples from those saved pixels. To evaluate the stored model instead:
`python dialog_check.py dialog_01 --report test_repeat`.

### 3. New question readers

```sh
python phrasing.py dialog_phrases_repeat
python test_phrasing.py runs/dialog_phrases_repeat
```

Both readers use [the fixed dialogue network](../runs/dialog_01/dialog.pt).
Training phrases live in [phrasing.py](../phrasing.py); the unseen sets
are in [blind_phrases.py](../blind_phrases.py). Treat the latter as test
data, not additional training phrases.

### 4. Fractions

```sh
python fractions_trial.py fraction_repeat
```

This generates both forms of every problem and runs four methods with
three seeds each. The image version uses the font in the upstream submodule.
The JSON lists and checkpoints are from seed 123; the report covers all seeds.

### 5 to 7. Geometry

```sh
python geometry_trial.py geometry_repeat
python geometry_double.py geometry_double_repeat
python geometry_sheet.py runs/geometry_double_repeat
python geometry_precision.py geometry_precision_repeat
```

The first two trainers compare four methods. The doubled experiment also
checks the archived [first geometry models](../runs/geometry_first/) as a
baseline. The precision experiment evaluates the archived
[drawing model](../runs/geometry_double/drawing.pt) and trains six networks.
You can run any trainer independently from this checkout.

## 5. Compare outputs

| Experiment | Reference files | Look for |
| --- | --- | --- |
| Captioning | [Primer](../runs/primer/results.json), [OCR](../runs/blind/), [Shifted](../runs/shifted_01/ocr/) | Template score vs exact OCR; intersection across offsets |
| Dialogue | [Original](../runs/dialog_01/test/), [Question readers](../runs/dialog_phrases_01/paired/) | Both turns correct, including failed first answers |
| Fractions | [Report](../runs/fraction_first/report.json) | Final accuracy, pairs, shuffled intermediate |
| Geometry | [First](../runs/geometry_first/report.json), [Doubled](../runs/geometry_double/report.json), [Precision](../runs/geometry_precision/report.json) | Near-line accuracy, gains and losses, raw vs written height error |

The fraction and original/doubled geometry folders include one checkpoint per
method (seed 123), not three. The precision folder includes all six checkpoints.
The first dialogue and its two new readers are separate from the XS model.
Do not expect byte-identical retraining across GPUs, software versions or
time limits. Compare actual steps, splits and seeds before comparing scores.

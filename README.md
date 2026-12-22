# Pixel Notebook

**Does a small neural network solve a problem better when it can read its own work?**

We started with a blank strip under a sketch. Then we let a network read its
last reply, print a number in the middle of a calculation, or draw a line
before deciding which side a point was on. These are seven small experiments
with separate models, not a single model that learned all seven tasks.

[Walk through the experiments](docs/EXPERIMENTS.md) · [Reproduce the runs](docs/REPRODUCE.md) · [Data and credits](docs/SOURCES.md) · [Saved outputs](runs/)

## What changed the answer?

Take **8, 4 and 2**. Move the fraction bar, and the same numbers ask a
different question. Our two-pass model had to choose the intermediate
number itself. A fixed printer put that number back on the page.

| Input | First prediction | Final prediction |
| --- | ---: | ---: |
| `(8 + 4) / 2` | 12 | 6 |
| `8 + (4 / 2)` | 2 | 10 |
| `(8 + 38) / 2` | 56 | 28 (correct: 23) |

These are [actual image-model predictions](runs/fraction_first/image_step.json)
for [held-out questions](runs/fraction_first/questions.json), seed 123. The
third example shows the cost of trusting a bad first step.

Across three seeds and 424 test expressions, image accuracy rose from
**63.36% to 87.03%** with an intermediate step. Character input improved
almost as much, from **65.02% to 86.24%**. The two-pass models received
extra supervision and a second inference pass. The result supports that
combination here, not a general advantage for images over text.

## Follow the notebook

| Step | What we changed | What we saw |
| --- | --- | --- |
| 1. [Caption a sketch](runs/shifted_01/preview.png) | Move the same drawing left or right. | Training at varied positions raised exact OCR matches at **all three** positions from 79 to 269 out of 320. |
| 2. [Read the last reply](runs/dialog_01/test/examples.png) | Ask "the other one" or "repeat". | Both turns were correct on 314/320 paths. Without history the second answer fell to 98/320. |
| 3. [Rephrase the question](runs/dialog_phrases_01/paired/scores.json) | Read the question as pixels or characters. | On new combinations, the pixel reader got 480/640 paths right; the character reader got 560/640. |
| 4. [Write a number](runs/fraction_first/report.json) | Answer directly or use a printed intermediate. | Both input formats benefited. Shuffling the intermediates cut accuracy to 2.75%. |
| 5. [Draw a line](runs/geometry_first/report.json) | Compare a direct answer, a hidden line, a list and a drawing. | The direct model was already perfect. We needed a harder test. |
| 6. [Move closer to the line](runs/geometry_double/sheet.png) | Add 39,882 near-line cases across training and test. | On the 8,004 new test cases, direct answers beat whole-cell drawings, 99.25% vs 97.01%. |
| 7. [Change the pen precision](runs/geometry_precision/report.json) | Record the same predicted heights more precisely. | One frozen checkpoint improved from 97.064% to 98.163%. Retraining with mixed precision reached 99.846% in one three-seed condition. |

### Same scene, different questions

The first row asks "What's on the left?" and "What's on the right?"
Each first reply leads to two possible follow-ups. The answer strips are
the network's output pixels, not retyped OCR. Notice what happens to
"repeat" when the question moves six pixels.

![Four versions of the same two-turn scene, including a shifted question that changes the answer.](runs/dialog_01/test/variants.png)

The Russian prompts and captions are part of the input and output data.
[English translations and source details](docs/SOURCES.md) explain how to read them.

## Check the numbers

With Python 3.10+ and Git, no GPU or packages required:

```sh
git clone --recurse-submodules https://github.com/YarilaFox/pixel-notebook.git
cd pixel-notebook
python verify.py
```

This checks saved readings, per-question predictions and reported aggregates.
It does not retrain models or rerun OCR. For more checks, the
[reproduction guide](docs/REPRODUCE.md) covers NumPy arrays, 23 PyTorch
checkpoints, the Russian OCR model and CUDA training. The
[full report](docs/EXPERIMENTS.md) explains the splits, controls and limits
of each comparison.

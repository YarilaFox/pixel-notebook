# Pixel Notebook experiments

We started with a sketch and a blank caption. Could a model draw the right word?
Could a second model use its own answer on the next turn? We then tested whether
writing down a number or drawing a line helped solve a problem.

## 1. Caption a drawing, then move it

**Setup**

1. [drawings.py](../drawings.py) took the first 2,112 bitmaps per class from
   [Google Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset)
   ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)): tree, house, sun,
   apple and car. We used the first 2,048 per class for training and the next 64
   for testing, giving 320 held-out drawings.
2. [trial.py](../trial.py) used the XS architecture from
   [Pixel is All You Need](https://github.com/bxzzcj/pixel-is-all-you-need)
   with our own training loop. A [12-step check](../runs/check192/results.json)
   at 192 x 192 measured time and memory, not accuracy. For the
   [primer run](../runs/primer/results.json),
   we centered one 32 x 32 sketch on a 64 x 64 page above a blank 64 x 16 strip.
   The target was the same page with a printed Russian label. We weighted the
   caption loss more heavily and trained for 1,500 updates.
3. At test time, XS generated a page from noise in five steps, conditioned on
   the input page. The preview pairs each original sketch with just the generated
   strip. The model saw each drawing separately.

**Observation.** The nearest printed template by pixel error was correct for
64/320 sketches before training and 289/320 after training. Before training,
every strip matched the same template. Even noise gets a class under this rule.

![First 25 test sketches after 1,500 updates. Each row shows a tree, house, sun, apple and car with generated Russian captions.](../runs/primer/preview_1500.png)

### Read the words independently

1. [readback.py](../readback.py) shuffled the strips, enlarged each fivefold,
   added white margins and sent only the strip to Tesseract's Russian OCR model. The
   reader saw neither the sketch nor a list of possible answers. We required an
   exact match after trimming outer whitespace. All five clean labels passed;
   neither a blank strip nor noise produced a target word.
2. We moved only the sketch, keeping the caption area, drawings and noise seed
   (812) fixed. Accuracy fell sharply, so [shifted.py](../shifted.py) fine-tuned
   the primer for [2,200 more updates](../runs/shifted_01/results.json).
   In each batch of 32, 24 offsets were sampled uniformly from the integers
   -12 through +12 and eight from {-12, 0, +12}. We retested the averaged weights.

**Observation.** Exact OCR matches on the same 320 drawings:

| Sketch position | [Primer](../runs/blind/scores.json) | [After fine-tuning](../runs/shifted_01/ocr/scores.json) |
| --- | ---: | ---: |
| Center | 286 | 295 |
| 12 px left | 149 | 287 |
| 12 px right | 131 | 288 |
| Correct at all three positions | 79 | 269 |

The last row counts drawings whose captions were correct at every offset.
[shifted_preview.py](../shifted_preview.py) sampled two test drawings per class
(seed 2026) and reused the strips sent to OCR. Each triplet shows left, center
and right. In the third row on the right, the same apple reads as "tree",
"apple" and "house".

![Ten sketches shown at three horizontal offsets apiece, with the original generated strips.](../runs/shifted_01/preview.png)

**Limits.** OCR agreement is not a human legibility score. In 88 of the 90
misses after fine-tuning, OCR read a different class word. We tested five labels, three
horizontal positions and a fixed caption area. The model never had to choose
where to write.

## 2. Use the first answer in a two-turn dialogue

**Setup**

1. We trained [Dialog](../dialog.py) from scratch for 2,400 updates. This was a
   **separate model**, not XS. A 96 x 64 grayscale page held two sketches, a
   previous answer strip (initially blank) and a printed Russian question in
   fixed positions. The question controlled how much weight each sketch received
   based on its position and similarity to the previous answer. A decoder
   produced all 1,024 answer pixels at once.
2. Training used neighboring classes in the five-class cycle above and slightly
   noisy printed answers as history. [dialog_check.py](../dialog_check.py)
   tested 80 scenes made from held-out sketches, with classes two positions
   apart in the cycle (eight scenes per ordered pair).
3. We asked about the left and right objects separately. Each first answer
   branched into two alternative follow-ups: "the other one" and "repeat".
   The only history was the model's own 8-bit answer strip, without the first
   question, OCR or corrections. We scored both words by exact OCR match.

**Observation.** With the original prompts, 158/160 first answers and 316/320
second answers were correct. [Both turns were correct](../runs/dialog_01/test/scores.json)
on 314/320 paths. On "repeat", OCR read the same word as on the first turn
160/160 times, including both mistakes. Erasing history reduced second-turn
accuracy to 98/320. Using the opposite branch's history while keeping the
original target gave 0/320.

**Limits.** These paths share first turns. The task covered four prompts and
one previous reply. We shifted the questions six pixels right in one test and
paraphrased them in another. First-turn accuracy stayed at 158/160 in both,
but "repeat" always produced the same OCR reading as "the other one".
Correct repeats fell from 158/160 to 0/160.

![The same scene with four renderings of the question and the model's actual responses.](../runs/dialog_01/test/variants.png)

## 3. Change how the question is read

**Setup**

1. [phrasing.py](../phrasing.py) froze the drawing, history and answer modules.
   We grouped 40 Russian phrases by hand into the four intents. Two new readers
   trained on the same phrases in the same order for 700 updates, learning to
   reproduce the original reader's attention signals for each intent.
2. One reader saw pixels with varying font weight, size and position.
   The [character reader](../text_control.py) saw character IDs for the current
   question only. In both models the sketches and previous answer remained pixels.
3. [test_phrasing.py](../test_phrasing.py) repeated the earlier checks on the
   same 80 scenes. For [two new prompt groups](../blind_phrases.py), we used
   40 fresh scenes with no sketch overlap with the first 80. Each group used
   four prompt sets and four paths per set per scene.

**Observation.** [Paths with both answers correct](../runs/dialog_phrases_01/paired/scores.json):

| Questions | Original reader | New pixel reader | Character reader |
| --- | ---: | ---: | ---: |
| Original | 314/320 | 314/320 | 314/320 |
| Regular instead of bold | 277/320 | 314/320 | 314/320 |
| Shifted 6 px right | 156/320 | 314/320 | 314/320 |
| Earlier paraphrases | 156/320 | 314/320 | 314/320 |
| New combinations | 171/640 | 480/640 | 560/640 |
| Phrases with unfamiliar words | 252/640 | 279/640 | 358/640 |

**Limits.** The first three rows are identical inputs for the character reader.
The earlier paraphrases were known during development. The character reader
led on the two new groups, but this was one run with different architectures
and parameter counts. The 640 paths per group reuse 40 scenes.

## 4. Print an intermediate number for fractions

**Setup**

1. [fractions_trial.py](../fractions_trial.py) paired `(a+b)/c` with `a+(b/c)`.
   Both positive operands were multiples of `c`, with `a <= 36`, `b <= 60` and
   `2 <= c <= 6`. We kept each pair together: 1,694 training expressions and
   424 test expressions (212 pairs). The inputs were either characters with
   explicit parentheses or [80 x 40 images](../fraction_ink.py) with a long
   or short fraction bar.
2. Each network predicted tens and units. A **fixed number printer** converted
   the prediction to characters or pixels, omitting a leading zero. The direct
   model answered once. The two-pass model first predicted `a+b` for the long
   bar or `b/c` for the short bar. The same network then saw the formula and
   its own printed number. No hidden state or ground-truth value passed
   between steps.
3. Each model had 165,908 parameters and took 900 updates. Per update, the
   direct model saw two batches of 128; the two-pass model saw one batch twice.
   Here and in both geometry experiments, means use seeds 123, 456 and 789
   on a fixed split.

**Observation.** [Mean accuracy](../runs/fraction_first/report.json):

| Input and method | Final answer | Both forms of a pair | Step and final answer |
| --- | ---: | ---: | ---: |
| Characters, direct | 65.02% | 46.86% | N/A |
| Characters, two passes | 86.24% | 75.63% | 84.99% |
| Image, direct | 63.36% | 45.44% | N/A |
| Image, two passes | 87.03% | 77.67% | 86.16% |

For seed 123, the image model printed 12 then answered 6 for `(8+4)/2`, but
printed 2 then answered 10 for `8+(4/2)`. It also printed 56 for `8+38` in
`(8+38)/2` and returned 28 instead of 23. Reassigning printed numbers across
test examples reduced mean final accuracy to 2.75% for both two-pass models.

**Limits.** Two passes helped in every run, but they added intermediate
supervision and a second inference pass. Images led by just 0.79 percentage
points on average with two passes, and characters led in the third run.
This does not establish an image advantage or test freehand writing.

## 5. Decide whether a point is above a line (`geometry_first`)

**Setup**

1. [geometry_data.py](../geometry_data.py) placed A and B on the left and right
   edges of a 25 x 25 grid, with y increasing downward. At an interior column, C
   was one, two or three cells above or below the rounded line AB. Reversing
   the endpoint heights never moved a line across the train/test split.
   We used 31,878 training cases and 8,004 test cases.
2. [geometry_trial.py](../geometry_trial.py) gave **every model the exact
   coordinates** of A, B and C, plus a marker for C. We trained four variants
   separately for 600 updates with matching initial weights and batches per seed.

| Variant | What the model did with the line |
| --- | --- |
| Direct | Answered above or below without line supervision. |
| Hidden | Learned to predict 25 heights from A and B, but the answer module never saw the predictions. |
| List | Read its own predicted heights rounded to whole cells as a sequence. |
| Drawing | Read the rounded predictions plotted on the grid, one point per column. |

No model received the true line at inference. Gradients did not pass through
the rounded record.

**Observation.** [Mean answer accuracy](../runs/geometry_first/report.json)
rounded to 100.00% for every variant. The hidden variant scored 99.988% in
one run. Erasing the predicted record at test time reduced mean accuracy to
50.89% for the list and 61.56% for the drawing.

**Limits.** Those interventions show that the models used their records.
They do not show a benefit over answering directly, which was already perfect.
The list and drawing also used different convolutional readers.

## 6. Move C closer to the line (`geometry_double`)

**Setup**

1. [geometry_double.py](../geometry_double.py) kept every original case and
   added a closer point in the same column, on the same side of AB. We rounded
   the exact line height to the nearest eighth of a cell, then offset C from
   that height by one, two or three eighths. The actual vertical gap ranged
   from 1/12 to 5/12 of a cell.
2. The models still received exact coordinates. The marker for C now split
   its intensity between adjacent rows, but the predicted line still used
   whole cells. We trained from scratch for 1,200 updates on 63,756 cases.

**Observation.** [Mean answer accuracy](../runs/geometry_double/report.json)
after training on both kinds of cases:

| Variant | Original 8,004 | Near-line 8,004 | All 16,008 |
| --- | ---: | ---: | ---: |
| Direct | 100% | 99.25% | 99.62% |
| Hidden | 100% | 99.11% | 99.55% |
| List | 100% | 96.28% | 98.14% |
| Drawing | 100% | 97.01% | 98.50% |

The direct model scored highest on the new cases. The report's `baseline`
tests the earlier weights on those cases for **seed 123 only**. For that seed,
direct accuracy went from 97.55% to 99.40% and drawing accuracy from 87.66%
to 97.06%.

**Limits.** Even a correctly rounded line can lose the detail needed to tell
whether C is above or below it. We changed difficulty, sampling order and the number
of updates along with dataset size, so the comparison cannot isolate the effect
of more data.

![Eight selected near-line cases, including errors. Orange marks C; blue shows the model's predicted line.](../runs/geometry_double/sheet.png)

## 7. Change the precision of the line

Suppose the line crosses a column at height 8.4 and C is at 8.25. On screen,
C is above the line. Record the line at row 8 instead, and C appears below it.
How much of the previous result came from rounding?

1. [geometry_precision.py](../geometry_precision.py) kept the same split,
   inputs and labels as experiment 6. Within each network, we recorded the
   same predicted heights at four resolutions. The code checks that the raw
   heights are identical before rounding. A fractional height splits ink
   between adjacent rows; the grid stays 25 x 25.
2. We first changed only the recording precision at inference for the
   [existing drawing checkpoint](../runs/geometry_double/drawing.pt) (seed 123).
3. We then trained two groups with different line targets: rounded to whole
   cells or to eighths of a cell. Each group used three seeds and 1,200 updates
   per seed. In every batch, 32 of the 128 cases used each recording resolution,
   in randomized order. The answer module still had access to the coordinates.

**Observation.** [Accuracy on the 8,004 near-line cases](../runs/geometry_precision/report.json):

| Line training target | Whole cell | Half | Quarter | Eighth |
| --- | ---: | ---: | ---: | ---: |
| Previous checkpoint, no retraining | 97.064% | 97.139% | 97.926% | 98.163% |
| Whole cells, mixed recording precision | 95.590% | 98.534% | 99.759% | 99.846% |
| Eighths, mixed recording precision | 93.945% | 98.355% | 99.763% | 99.788% |

For the previous checkpoint, moving from whole cells to eighths corrected 227
answers but broke 139 others. Finer supervision reduced mean absolute raw
height error across the full test set from 0.06830 to 0.01589 cells. It did
not give better final accuracy at the finest recording resolution.

**Rounding alone.** For each near-line case, compute the true height
`(yA * (24 - xC) + yB * xC) / 24`, round it to the given resolution
(ties toward larger y), then compare it to C. No neural network is involved.
Run [verify.py](../verify.py) with `--geometry` to repeat the calculation.

| Recording resolution | Correct side | Tied with C | Wrong side |
| --- | ---: | ---: | ---: |
| Whole cell | 69.79% | 11.44% | 18.77% |
| Half | 85.21% | 11.44% | 3.35% |
| Quarter | 91.90% | 8.10% | 0% |
| Eighth | 100% | 0% | 0% |

**Limits.** This diagnostic is not an accuracy ceiling: the network sees more
than one rounded height. The within-network test isolates how a trained reader
responds to changing precision. Comparing a newly trained reader with the old
direct baseline also changes training, so this is not proof that drawing is
generally better than answering directly.

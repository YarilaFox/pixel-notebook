# Sources and materials

[Overview](../README.md) · [Experiments](EXPERIMENTS.md) · [Setup and commands](REPRODUCE.md)

## What came from elsewhere?

| Resource | What we used |
| --- | --- |
| [Pixel is All You Need](https://github.com/bxzzcj/pixel-is-all-you-need/tree/e548b0d46474516bcccda0745953f83a54e9fb8a) | The XS network architecture (7,561,024 parameters) for captioning, trained here from scratch. The Git submodule `upstream` pins the version. [Upstream MIT license](https://github.com/bxzzcj/pixel-is-all-you-need/blob/e548b0d46474516bcccda0745953f83a54e9fb8a/LICENSE). |
| [Liberation fonts](https://github.com/bxzzcj/pixel-is-all-you-need/tree/e548b0d46474516bcccda0745953f83a54e9fb8a/assets) | Sans for labels, questions and figures; Mono for numbers. These font files have [separate terms](https://github.com/bxzzcj/pixel-is-all-you-need/blob/e548b0d46474516bcccda0745953f83a54e9fb8a/assets/License.txt). |
| [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset) | Google Creative Lab and Quick, Draw! participants, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Five bitmap categories. We selected, resized, inverted and positioned sketches on grayscale pages and combined them with prompts or predictions. The example sheets and saved scene arrays include adapted sketches. |
| [Tesseract](https://github.com/tesseract-ocr/tesseract) and [tesserocr](https://github.com/sirfz/tesserocr) | Independent OCR for the generated word strips. We used [Russian LSTM data](https://github.com/tesseract-ocr/tessdata_best/blob/main/rus.traineddata) from [tessdata_best](https://github.com/tesseract-ocr/tessdata_best/blob/main/LICENSE). [prepare_ocr.py](../prepare_ocr.py) checks the file digest. The reader does not choose from the five target words. |
| [PyTorch](https://pytorch.org/), [NumPy](https://numpy.org/), [Pillow](https://python-pillow.org/) | Training and inference, dataset construction and numerical checks, rasterization and figure layout. See [versions](../requirements.txt) and [OCR setup](REPRODUCE.md). |

The licenses above apply to the respective third-party materials. The
upstream project's license does not automatically cover the rest of this repository.

## What was made here?

- [Drawing subset and pages](../drawings.py): the first 2,112 bitmaps in each
  category, split by index into 2,048 training and 64 test sketches. The raw
  subset is downloaded on demand, not included as a separate dataset.
- [Caption training](../trial.py), [position fine-tuning](../shifted.py) and
  [independent OCR evaluation](../readback.py). No pretrained XS weights were needed.
- A separate [dialogue network](../dialog.py), [evaluation](../dialog_check.py),
  [pixel reader training](../phrasing.py), [character control](../text_control.py)
  and [held-out prompts](../blind_phrases.py). These are constructed tasks,
  not transcripts of real conversations.
- Synthetic [fraction expressions](../fractions_trial.py), a [fixed printer](../fraction_ink.py)
  and [geometry cases](../geometry_data.py). The test labels come from arithmetic.
  The learned intermediate number and learned line come from the models.
- [Run archive](../runs/): state dictionaries, metrics, selected predictions,
  example sheets and controls. The reproduction guide specifies which seeds
  have saved checkpoints and per-case outputs.

## Reading the Russian examples

The model inputs, its pixel outputs and the OCR records retain their original
language. Translating them would change the measured task.

| Sketch | Printed target | Original question | English meaning |
| --- | --- | --- | --- |
| Tree | дерево | что слева? | What's on the left? |
| House | дом | что справа? | What's on the right? |
| Sun | солнце | а другой? | What about the other one? |
| Apple | яблоко | повтори | Repeat. |
| Car | машина | | |

The vocabulary and question columns are independent. Any question can refer to
any of the five objects. For example, `скажи опять` and `скажи заново` both ask
for the previous answer again, even though they look different on the page.

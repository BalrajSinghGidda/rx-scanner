# AI Medical Prescription & Pharmacy Scanner

TR-102 educational project demonstrating a complete printed-prescription
analysis pipeline:

**image -> OpenCV text regions -> Tesseract OCR -> fuzzy drug matching ->
scikit-learn category prediction -> Streamlit dashboard**

> **Educational use only. Not medical advice.** This prototype is not a
> clinical tool and must not be used for diagnosis, treatment, or dosage
> decisions.

## What it does

- Accepts a printed medicine box, strip, or typed prescription image.
- Detects likely text regions with OpenCV, removing long table rules so
  medicine rows in table-style prescriptions are preserved.
- Runs OCR on grayscale, upscaled regions using Tesseract, with a
  whole-image fallback when no text boxes are found.
- Cleans OCR output and repairs likely spelling errors with RapidFuzz
  against a merged offline vocabulary of 16,080 names (1,371 training drug
  names plus 14,710 RxNorm ingredient names).
- Recognises a small demonstration set of brand names (Telvas, Glycomet GP,
  Atorva) and shows their known active ingredients.
- Applies a conservative decision gate: only tokens of at least six
  characters with a fuzzy score of 85 or higher, plus known ingredients,
  influence the prediction.
- Predicts one of seven broad categories:
  Painkiller, Antibiotic, Antihistamine / Allergy, Antihypertensive,
  Antidiabetic, Psychiatric, or Contraceptive.
- Displays the original image, processed image, OCR text, matches, category,
  and confidence in Streamlit.

The model is trained on drug names from the Drugs.com review dataset. Labels
are derived from review conditions, filtered by a 70% per-drug purity rule, and
split by unique drug name to avoid row leakage.

## Setup on WSL Ubuntu

Work in the Linux filesystem rather than `/mnt/c` for better performance.

```bash
cd ~/rx-scanner
python3 -m venv .venv
source .venv/bin/activate
sudo apt update
sudo apt install -y tesseract-ocr
```

Configure the Kaggle CLI using your Kaggle account, then run the one-command
bootstrap script:

```bash
./setup.sh
```

The script installs `requirements.txt`, downloads NLTK stop-words, verifies
Tesseract and Kaggle CLI availability, downloads the raw dataset, rebuilds the
processed dataset and model, evaluates it, and runs the tests. It is safe to
run again; an existing raw dataset is not downloaded twice.

The Kaggle dataset is `jessicali9530/kuc-hackathon-winter-2018`. The CLI must
already be authenticated because credentials must never be stored in this
repository. Raw data and the virtual environment are intentionally ignored by
Git.

## Train and evaluate

```bash
python -m train.build_dataset
python -m train.build_vocabulary   # refresh RxNorm ingredient names
python -m train.train_model
python -m train.evaluate
```

Generated artifacts:

- `data/processed/drug_categories.csv`
- `models/model.joblib`
- `models/vocab.json`
- `models/rxnorm_vocab.json`
- `models/brand_ingredients.json` (three demonstration brands)
- `reports/condition_counts.csv`
- `reports/metrics.json`
- `reports/confusion_matrix.png`

## Run the application

```bash
streamlit run app.py
```

Open **http://localhost:8501** in the Windows browser. WSL2 normally forwards
localhost automatically. The sidebar also provides safe synthetic sample
images in `data/samples/`.

For a command-line image check:

```bash
python -m src.pipeline data/samples/synthetic_amoxicillin.png
```

## Test

```bash
pytest -q
```

## Results

The deterministic hold-out split contains 275 unique drugs. Logistic
Regression was selected over Random Forest:

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Logistic Regression | 0.6800 | 0.6829 |
| Random Forest | 0.6400 | 0.6587 |

The final labelled dataset contains 1,371 unique drugs:

| Category | Drugs |
|---|---:|
| Painkiller | 438 |
| Psychiatric | 197 |
| Contraceptive | 191 |
| Antihistamine / Allergy | 169 |
| Antihypertensive | 152 |
| Antibiotic | 127 |
| Antidiabetic | 97 |

Synthetic smoke tests produced Antibiotic for amoxicillin (0.797),
Painkiller for aspirin (0.390), and Antidiabetic for metformin (0.463).
The last two fall below the 0.50 warning threshold.

Per-class F1 is strongest for Antidiabetic (0.809) and Antihypertensive
(0.772) and weakest for Psychiatric (0.494); see `reports/metrics.json` and
`reports/confusion_matrix.png`. A majority-class baseline (always
Painkiller) would score about 0.305 accuracy on the same hold-out set.

## Project structure

```text
app.py                     Streamlit interface
src/vision.py              OpenCV preprocessing and text boxes
src/ocr.py                 Tesseract OCR
src/nlp.py                 cleaning and fuzzy matching
src/predict.py             saved-model inference
src/pipeline.py            plain-Python end-to-end pipeline
train/build_dataset.py     condition cleaning and label construction
train/build_vocabulary.py  RxNorm ingredient vocabulary download
train/train_model.py       model comparison and saving
train/evaluate.py          metrics and confusion matrix
data/samples/              synthetic demonstration images
models/                    saved model and vocabulary
reports/                   measured evaluation outputs
tests/                     smoke and regression tests
docs/                      report and demonstration materials
```

## Limitations and future work

- Printed text only; handwriting is unsupported.
- OCR is sensitive to blur, glare, curved packaging, small fonts, and table
  layouts.
- Categories are coarse labels derived from review conditions, not official
  pharmacological classifications.
- The classifier predicts a category from drug-name evidence; it does not
  validate prescriptions, dosage, interactions, or patient safety.
- Confidence is a model score, not medical certainty.
- No measured end-to-end accuracy: the planned 15-20 image benchmark with
  ground-truth text has not been completed, and model scores exclude OCR
  errors.
- The brand table holds only three demonstration brands; many regional
  brand names are absent.
- The model and vocabulary are reloaded on each analysis, and no latency
  benchmark was recorded.
- Future improvements include a larger verified regional vocabulary, a
  measured OCR benchmark, model/vocabulary caching, better document layout
  handling, and human review.

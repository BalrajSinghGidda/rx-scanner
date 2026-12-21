# Project Progress

## Status

- Current phase: Phase 5 - Polish and documentation
- Overall progress: 100%
- Next action: TR-102 external demonstration on 22 December 2026 at 1 pm;
  no further feature work
- Deadline: 3 November 2026 has passed; work is maintenance only
- Report alignment: checked against `TR-102_Training_Report_Formatted_Final.pdf`
  on 2026-12-22 (see Log). Where the report's older smoke-test confidences
  differ from the current saved model, the measured values below are the
  ones the delivered app produces.

## Checklist

- [x] Phase 0: WSL setup, dependencies, scaffold, and environment check
- [x] Phase 1: Inspect condition values and approve category mapping
- [x] Phase 2: Build labelled dataset, train models, and evaluate
- [x] Phase 3: Implement vision, OCR, NLP, and analysis pipeline
- [x] Phase 4: Build and verify the Streamlit UI
- [x] Phase 5: Polish README, report outline, and demo script
- [x] Phase 3 refinement: table-rule removal, RxNorm vocabulary, brand-to-
  ingredient layer, and conservative decision gate brought from the
  `test/ocr-improvements` branch into `master`
- [x] Final verification: automated tests, synthetic samples, and Streamlit
  UI re-run before the external demonstration

## Decisions

- 2026-10-30: Use the repository's existing WSL virtual environment and
  `opencv-python-headless` as required by the project specification.
- 2026-10-30: Keep the initial scaffold minimal; implementation modules will be
  added phase by phase so each change can be tested and explained.
- 2026-10-30: Phase 1 will first preserve the real top-100 condition counts
  before any condition-to-category mapping is applied.
- 2026-10-30: Approved seven-category mapping: Painkiller, Antibiotic,
  Antihistamine / Allergy, Antihypertensive, Antidiabetic, Psychiatric, and
  Contraceptive. Normalize truncated dataset labels ending in `Disorde` to
  `Disorder` when defining the mapping; skip ambiguous or unsupported labels.
- 2026-10-30: Apply a 70% per-drug label-purity threshold and retain only
  categories with at least 20 unique drugs, as required by the specification.
- 2026-10-31: Replaced the README stub with setup, usage, measured results,
  project structure, and limitations.
- 2026-10-31: Added the report outline with the measured model comparison,
  dataset counts, smoke-test results, limitations, and future work.
- 2026-10-31: Added the three-minute demonstration script with fallback steps
  and the measured synthetic sample results.
- 2026-10-31: OCR experiments for table-style prescriptions were developed on
  the `test/ocr-improvements` branch; the four changes that worked (table
  prescription text extraction, offline RxNorm vocabulary gate, known brand
  ingredients, and the decision gate) were brought into `master`. An online
  drug-lookup experiment stayed on that branch and is not part of the
  delivered `app.py`.
- 2026-10-31: Table rules are removed in vision/OCR preprocessing so medicine
  rows in table-style prescriptions are preserved instead of being returned
  as text boxes.
- 2026-10-31: The matching vocabulary merges 1,371 training drug names
  (`models/vocab.json`) with 14,710 RxNorm ingredient names
  (`models/rxnorm_vocab.json`, built by `train/build_vocabulary.py`) for
  16,080 unique names used offline.
- 2026-10-31: A small demonstration brand table (`models/brand_ingredients.json`,
  three brands: Telvas, Glycomet GP, Atorva) maps known brands to active
  ingredients; it is not a real brand database.
- 2026-10-31: Conservative decision gate: only alphabetic tokens of at least
  six characters with a fuzzy score of 85 or higher, plus known brand
  ingredients, can influence the category prediction. Whole prescription
  prose is never fed to the classifier.

## Results

- Environment checks passed: Python 3.14.4, Tesseract 5.5.0, required Python
  imports, and NLTK English stop-words.
- Phase 1 condition counts are recorded in `reports/condition_counts.csv`
  (top 100; most frequent: Birth Control 38,436, Depression 12,164, Pain
  8,245, Anxiety 7,812).
- Phase 2 labelled data is saved to `data/processed/drug_categories.csv`
  (one row per drug). 43 conditions were mapped to the seven categories;
  ambiguous conditions were skipped rather than forced into a label.
- The best trained inference pipeline is saved to `models/model.joblib`
  (TF-IDF vectoriser and classifier together), with vocabularies in
  `models/vocab.json` and `models/rxnorm_vocab.json`.
- Hold-out model comparison: Logistic Regression accuracy 0.6800, macro-F1
  0.6829; Random Forest accuracy 0.6400, macro-F1 0.6587. Logistic Regression
  was selected by macro-F1.
- Final labelled dataset: 1,371 unique drugs across seven categories:
  Painkiller 438, Psychiatric 197, Contraceptive 191,
  Antihistamine / Allergy 169, Antihypertensive 152, Antibiotic 127,
  Antidiabetic 97.
- Saved model evaluation on 275 hold-out drugs: accuracy 0.6800 and macro-F1
  0.6829.
- Saved evaluation outputs: `reports/metrics.json` and
  `reports/confusion_matrix.png`. Per-class F1 is strongest for Antidiabetic
  (0.809) and Antihypertensive (0.772) and weakest for Psychiatric (0.494);
  Antibiotic recall is 0.467. A majority-class baseline (always Painkiller,
  84 of 275) would score about 0.305 accuracy.
- Model configuration: character n-gram TF-IDF (`char_wb`, n-grams 2-5,
  `min_df=2`); Logistic Regression (`max_iter=1000`, balanced class weights)
  versus Random Forest (300 trees, balanced), `random_state=42`, split with
  `GroupShuffleSplit` (20% test, grouped by drug name), selected by macro-F1.
- Phase 3 includes three clearly labelled synthetic samples because the samples
  directory had no user-provided images. Re-verified OCR and prediction smoke
  tests: `synthetic_amoxicillin.png` -> Antibiotic (0.797),
  `synthetic_aspirin.png` -> Painkiller (0.390), and
  `synthetic_metformin.png` -> Antidiabetic (0.463). The last two trigger the
  below-50% confidence warning.
- Phase 4 UI implemented in `app.py` with upload/sample selection, permanent
  educational-use banner, side-by-side image display, result cards, and
  low-confidence warnings.
- Added `pytest.ini` so test imports resolve from the repository root even when
  the pytest launcher is not the virtualenv's executable.
- README now documents reproducible WSL setup, training/evaluation commands,
  measured results, limitations, and the final project structure.
- Report outline added at `docs/report_outline.md` with only computed metrics.
- Demo walkthrough added at `docs/demo_script.md` with exact WSL and Streamlit
  steps.
- Added `setup.sh` so a fresh clone can install dependencies, fetch the Kaggle
  data, rebuild artifacts, evaluate the model, and run tests in one command.
  `python -m train.build_vocabulary` separately refreshes the RxNorm names.
- Automated tests: five pytest checks (project structure, NLP
  cleaning/matching/brand lookup, sorted vision boxes, table rules not
  returned as boxes, structured pipeline result). Re-run on 2026-12-22:
  5 passed.
- Report test cases re-run on 2026-12-22: an invalid upload is rejected with
  "The selected file is not a supported image."; a blank image returns no
  boxes, whole-image OCR fallback, and "No readable text found." with no
  prediction; aspirin/metformin samples trigger the below-50% warning; and
  rendered "Telvas 40 mg" text shows telmisartan and predicts
  Antihypertensive.
- Streamlit UI re-verified on 2026-12-22: the app serves on
  `http://127.0.0.1:8501`, the sample selector lists the three synthetic
  samples, and selecting amoxicillin renders the original/processed images,
  extracted text, matched drug, and Antibiotic prediction without errors.
  The report's UI screenshots (Figures 5.1-5.4) use an uploaded Glipcrin
  MP-500 box image (`GLIPCRIN.jpg`), which is not bundled in the repository.

## Limitations (as stated in the report)

- No measured end-to-end accuracy: the planned 15-20 image test table with
  ground-truth text has not been completed, so real-photograph success rate
  is not claimed. Model scores measure category prediction from a correct
  drug name and exclude OCR errors.
- Printed text only; handwriting is unsupported. OCR is sensitive to blur,
  glare, curved packaging, tiny/stylised fonts, and table layouts.
- Categories are coarse labels derived from review conditions, not an
  official pharmacological classification; Psychiatric and Painkiller
  overlap in the labels.
- The brand table holds only three demonstration brands, so many regional
  brand names are absent.
- Confidence is the classifier's highest class probability, not a measure of
  medical correctness. The model and vocabulary are reloaded on each
  analysis, and no latency benchmark was recorded.
- Educational prototype only: no diagnosis, dosage, interaction, or
  treatment advice; results require human review.

## Blockers / Questions for user

- None.

## Log

- 2026-12-22: Aligned this log, the README, and the report outline with the
  final TR-102 report before the external demonstration: recorded the
  table-rule removal, RxNorm vocabulary (16,080 merged names), three-brand
  ingredient layer, six-character/85-score decision gate, branch workflow
  (online lookup excluded from the delivered app), per-class results,
  limitations, and the re-run test cases above. The report's Tables 4.4/5.4
  still quote older smoke-test confidences (0.515/0.730/0.657); the current
  saved model measures 0.797/0.390/0.463, which is what the app shows.
- 2026-12-19: Repaired the local `.venv` Python symlinks and downloaded NLTK
  stop-words; tests, CLI samples, training, evaluation, and Streamlit run.
- 2026-12-19: Corrected stale sample confidence figures in README, report
  outline, and demo script after rebuilding and re-running the saved model.
- 2026-12-19: Replaced deprecated `use_container_width` with `width="stretch"`
  in the Streamlit image view; AppTest renders all samples without warnings.
- 2026-12-19: Removed the unused `six` dependency; `pip check` reports no broken
  requirements without it.
- 2026-12-19: Restored tracked file permissions to 644; `setup.sh` remains the
  only executable script.
- 2026-10-31: Completed Phase 5 documentation with `docs/demo_script.md`;
  README, report outline, and demo instructions are now committed.
- 2026-10-31: Added the fresh-clone bootstrap script and documented the
  two-prerequisite setup: create `.venv` and configure Kaggle CLI.
- 2026-10-31: Updated repository instructions so `setup.sh` is the canonical
  post-clone setup path.
- 2026-10-31: Added `docs/report_outline.md` with methodology, real results,
  failure analysis, safety limits, and future work.
- 2026-10-31: Replaced the README stub with complete setup, usage, results,
  and limitations documentation.
- 2026-10-30: Added the initial scaffold and verified the development environment.
- 2026-10-30: Loaded both raw review files and added condition exploration.
- 2026-10-30: Reviewed the top-100 condition list and approved the category
  mapping with the spelling normalization for truncated `Disorde` labels.
- 2026-10-30: Built the first filtered drug-category dataset using the approved
  mapping and purity rules.
- 2026-10-30: Trained both required classifiers with a unique-drug hold-out
  split and saved the Logistic Regression pipeline as the best model.
- 2026-10-30: Evaluated the saved pipeline and generated per-class metrics and
  a confusion matrix.
- 2026-10-30: Implemented OpenCV vision, Tesseract OCR, NLP matching, offline
  prediction, the plain-Python analysis pipeline, CLI, and focused tests.
- 2026-10-31: Implemented the Streamlit dashboard around the Phase 3 pipeline.
- 2026-10-31: Fixed pytest module discovery for direct `pytest -q` execution.
- 2026-10-31: Started OCR experiments on a low-resolution table prescription;
  line removal, stronger upscaling, whole-image quality selection, and
  filtering of prescription boilerplate tokens were added on the test branch.
- On the attached prescription smoke test, OCR now recovers medicine-name
  lines such as ABCIXIMAB, VOMILAST, DOXYLAMINE, ZOCLAR, CLARITHROMYCIN,
  GESTAKIND, and ISOXSUPRINE; the names remain imperfect because the source
  image is only 470x335 pixels and several names are absent from the model
  vocabulary.
- RxNorm ingredient names can be downloaded during setup with
  `python -m train.build_vocabulary`; the generated vocabulary is used offline
  alongside the training vocabulary.
- The pipeline applies a conservative decision gate: only alphabetic tokens of
  at least six characters and fuzzy scores of 85 or higher can influence the
  category prediction, reducing matches on words such as `tab`, `fever`, and
  `malaria`.
- Table-rule removal was added to vision preprocessing; on the high-resolution
  monochrome sheet, OCR now preserves the medicine rows and on the hypertension
  form it reads `Telvas`, `Glycomet`, and `Atorva` in context. Generic advice
  words are excluded from drug matching.
- Added a small offline brand-to-active-ingredient layer for the synthetic
  hypertension form: Telvas -> telmisartan, Glycomet GP -> glimepiride plus
  metformin hydrochloride, and Atorva -> atorvastatin. Category prediction now
  uses only reliable drug/ingredient evidence and does not fall back to all
  prescription prose.

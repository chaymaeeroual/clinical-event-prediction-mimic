Predicting the Next Clinical Event and Time-to-Event on MIMIC-IV

End-to-end Data Engineering + Machine Learning pipeline built for my end-of-studies project (PFA) at ESI Rabat. From the relational tables of the MIMIC-IV Clinical Database Demo to a model that predicts, for a hospital stay:

the next clinical event (6 classes), and
the time until that event (7 time intervals).

The prediction scope is a single hospital stay (hadm_id). Raw data is the public MIMIC-IV Demo; no real patient is identifiable.

Pipeline overview
MIMIC-IV Demo (12 tables)
   └─► Data quality & referential integrity checks
        └─► Cleaning, transformation, one row per clinical event
             └─► Feature engineering (66 features) + sequences (window of 5 events)
                  └─► Augmentation: TimeGAN (synthetic sequences) + SMOTE (class balancing)
                       └─► Models: tabular (LightGBM, CatBoost, XGBoost) vs sequential (GRU)
Stage	What it does	Code
Data quality	Completeness, uniqueness, validity (types, ranges, allowed values), date consistency; any anomaly stops the pipeline	pipeline/data_pipeline/dataquality.py
Integrity	10 single-key and 2 double-key foreign-key checks (orphan rows) with DuckDB	pipeline/data_pipeline/integrity.py
Features / events	One feature module per source table, merged into one row per event	pipeline/data_pipeline/*_features.py, events_labels.py, merge_features.py
Preprocessing	Encoding, normalisation, padding, train/validation/test split by stay	pipeline/preprocessing_pipeline/
Augmentation	TimeGAN on sequences + merge with real data	pipeline/augmentation_pipeline/
Modelling	LightGBM, CatBoost, XGBoost, Random Forest, GRU	pipeline/model/
Prediction targets
Next event (6 classes): HOSPITAL_ADMISSION, HOSPITAL_DISCHARGE, ICU_STAY_START, MECHANICAL_VENTILATION_START, HOSPITAL_DEATH, DIALYSIS_START.
Time-to-event (7 intervals): < 1 h, 1–6 h, 6–24 h, 1–3 days, 3–7 days, 7–30 days, > 30 days.
Data at a glance
275 hospital stays, 734 clinical events.
Split by stay: 154 train / 71 validation / 50 test.
Training set: 420 real rows + 432 TimeGAN rows + 1,680 SMOTE rows.
Validation and test contain real stays only.
Technology

Python · pandas · NumPy · DuckDB · scikit-learn · LightGBM · CatBoost · XGBoost · PyTorch (TimeGAN, GRU) · imbalanced-learn (SMOTE) · SQLite

Results (indicative)
Task	Model	Metric	Score
Next event	LightGBM	accuracy / balanced accuracy	0.695 / 0.459
Time-to-event	CatBoost (log target)	exact interval / within ±1 interval	0.439 / 0.683
Next event	GRU (sequential)	accuracy / balanced accuracy (test, n = 82)	0.537 / 0.273

With very little data, tabular models were more stable than the sequential model. TimeGAN quality score: 81.4 / 100 (feature-mean error 0.004, temporal-dynamics error 0.012). Scores come from a small dataset and should be read as an order of magnitude, not as a clinical benchmark.

Repository structure
data/         raw (original/), features, events, sequences, splits, model-ready sets
pipeline/     data_pipeline · preprocessing_pipeline · augmentation_pipeline · model
artifacts/    encoders, scalers, TimeGAN outputs, GRU model, evaluation figures
notebooks/    data quality and transformation notebooks
Getting started
bash
python -m venv venv && source venv/bin/activate    # Windows: venv\Scripts\activate
pip install -r requirements.txt

Run order: data_pipeline → preprocessing_pipeline → augmentation_pipeline → model. Scripts import each other by file name, so run each one from inside its own folder.

Known limitations
Very small dataset (MIMIC-IV Demo): scores are fragile and rare classes are poorly predicted.
Training data is on a raw scale while the saved validation/test CSVs are MinMax-scaled; models must be evaluated after inverting the scaling with artifacts/scaler.pkl.
TimeGAN keeps the feature means but exaggerates correlations between variables.
Roadmap

Docker, CI, experiment tracking (MLflow), drift monitoring, cloud deployment, evaluation on the full MIMIC-IV.

Data and license

Data: MIMIC-IV Clinical Database Demo (PhysioNet, Open Database License). Please cite the MIMIC-IV paper (Johnson et al., 2023) if you reuse it. Code: add a LICENSE file (for example MIT) before publishing.

Author

Chaymae Eroual, ESI Rabat (École des Sciences de l'Information) · Data Engineering & Machine Learning

# BMDS2114 Machine Learning

This project predicts one of three `accident_severity` classes: `no_accident`, `minor`, or `major`. The model scripts use a shared stratified train/test split and encoded features created by `preprocessing.py`.

## Project files

- `preprocessing.py` reads `traffic_data.csv` in chunks, cleans invalid values, removes duplicate rows, and creates a stratified 80/20 train/test split. It fits preprocessing on the training data only: numeric missing values are filled with the median, categorical missing values with the most frequent value, numeric columns are standardized, `month` is encoded as sine/cosine, ordinal values are coded in order, and nominal values are one-hot encoded. Processed Parquet files and the fitted preprocessor are saved under `data/processed/`.
- `KNN.py` trains a 15-neighbor distance-weighted KNN model on a reproducible stratified sample of 25,000 training rows. It evaluates on the full held-out test split in batches and saves metrics, per-class results, a confusion matrix, and the model under `results/knn/`.
- `LR.py` compares Logistic Regression settings on a stratified sample of up to 100,000 training rows, tunes the regularization strength, and searches class thresholds using out-of-fold predictions. It then fits the final model on all training rows and evaluates on the full test split. Results and feature coefficients are saved under `results/logistic_regression/`.
- `SVM.py` **trains a kernel Support Vector Machine. It compares a baseline RBF configuration against a randomized search over kernel, `C`, and `gamma`, then fine-tunes around the best configuration. Because exact `SVC` is expensive on large data, it trains on a stratified sample of the training set and evaluates on a stratified sample of the held-out test set, mirroring the KNN sampling approach; the sample sizes are logged and recorded in `results/svm/best_params.json`. Comparison metrics, classification reports, confusion matrices, and the best model are saved under `results/svm/`.**
- `XGB.py` trains and compares an XGBoost baseline, a fine-tuned XGBoost model, and an equal-weight soft-voting ensemble of fine-tuned XGBoost and Random Forest. Both XGBoost models use balanced per-row training weights. XGBoost uses up to 1,000,000 stratified training rows and three-fold CV for a 20-trial randomized parameter search; CV F1 is unweighted macro F1, comparable to test Macro F1. Random Forest uses up to 80,000 rows for an eight-trial, three-fold parameter search, compares `None` and balanced weights on a held-out validation subset using mean4, then fits on up to 250,000 training rows. Ensemble probabilities use a fixed 50/50 blend. The script saves XGBoost comparison outputs and UI charts under `results/xgboost_final/`, standalone Random Forest outputs under `results/random_forest/`, and ensemble reports/comparisons under `results/rf_xgb_ensemble/`.
- `MLP.py` trains a baseline and a tuned feedforward neural network. It uses up to 100,000 stratified rows for three-fold cross-validation, runs coarse and fine randomized searches for the tuned version, and fits the final model on up to 500,000 training rows. It saves metrics, confusion-matrix plots, permutation-importance results, and model files under `results/mlp/`.
- `UI.py` provides prediction, model comparison, Major-scenario exploration, and feature-signal views for KNN, Logistic Regression, **SVM**, XGBoost (including the RF ensemble), and MLP. Selecting XGBoost predicts with the ensemble and shows one comparison table for the XGBoost baseline, fine-tuned model, and ensemble.

## Setup and run

Place `traffic_data.csv` in the project root. Install the dependencies and create the shared processed split before training models:

```powershell
pip install -r requirements.txt
python preprocessing.py
```

Run one or more model scripts:

```powershell
python KNN.py
python LR.py
python SVM.py
python XGB.py
python MLP.py
```

`MLP.py` runs both baseline and tuned stages by default. To run one stage only:

```powershell
python MLP.py --stage baseline
python MLP.py --stage tuned
```

Start the Streamlit application:

```powershell
streamlit run UI.py
```

## Current scope

The implemented model scripts are KNN, Logistic Regression, **Support Vector Machine**, XGBoost (including its Random Forest component and ensemble), and MLP. There is no separate Random Forest script, LightGBM model, or learned ensemble weight. Missing-value handling uses the median / most-frequent strategy described above; alternative strategies have not been compared. The code does not yet run a feature-selection-and-retraining experiment or report test metrics grouped by weather or road class. The UI compares saved model results, but it does not automatically select a single winning model.

The XGBoost error-feature chart compares average encoded feature values for correct and incorrect test predictions. It is descriptive and does not establish that a feature caused an error. Some input fields, including visibility and junction type, may be severity-conditioned in the source data; interpret predictive results with that context in mind.

# BMDS2114 Machine Learning

The project predicts one of three `accident_severity` classes using the shared split and preprocessing in `preprocessing.py`.

## Models

- `KNN.py`: distance based baseline. Exact neighbor search uses 25,000 stratified training rows and evaluates on a stratified 10,000 row sample of the held out test set. Its report records the sample sizes.
- `RandomForest.py`: baseline, randomized search, and fine tuning.
- `XGB.py`: baseline, randomized search, and fine tuning.
- `MLP.py`: feedforward neural network with baseline and fine tuning. The before-and-after metrics are saved in `results/mlp/comparison.csv`.

Preprocessing standardizes numeric features and encodes categorical inputs. The current feature set includes visibility and junction type. The dataset description says these are partly severity conditioned, so interpret scores accordingly if the intended use is prediction before an accident.

```powershell
python preprocessing.py
python KNN.py
python RandomForest.py
python XGB.py
python MLP.py
streamlit run UI.py
```

The Streamlit app compares available model results and supports predictions. Model outputs are saved under `results/`.

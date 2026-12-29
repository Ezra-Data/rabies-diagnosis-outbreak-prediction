# Rabies Diagnosis & Outbreak Prediction

This project uses machine learning to flag possible rabies cases in animals and people, and to predict how many suspected rabies cases a ward may see each month.

All seven models are written from scratch in NumPy and compared with simple baselines.

**Read the report first:** [report/Ezra_Ogechi_DSAIL_Report.pdf](report/Ezra_Ogechi_DSAIL_Report.pdf) (3 pages).

## Dataset

- **Name:** Machine Learning Dataset for Rabies Diagnosis and Outbreak Prediction
- **Authors:** Emmanuel, A., Chaula, R., Mzurikwao, D., Lushasi, K., Changalucha, J. (2023), version 2
- **Source:** [Zenodo](https://doi.org/10.5281/zenodo.10068758) (DOI 10.5281/zenodo.10068758)
- **Licence:** CC BY 4.0

## Files

Keep all of these in the same folder. The notebook imports the model files, and the saved models need them to load.

| File | What it is |
|---|---|
| `Rabies_Diagnosis_And_Outbreak_Prediction.ipynb` | The full project, from data analysis to monitoring |
| `Logistic_Regression.py`, `Decision_Tree.py`, `Random_Forest.py`, `Gradient_Boosting.py`, `Poisson_Regression.py`, `Ridge_Regression.py` | The models, written from scratch |
| `encoded_animals.csv`, `encoded_patients.csv`, `encoded_outbreak.csv` | The data |
| `metadata.xlsx` | Explains each column and its codes |
| `report/Ezra_Ogechi_DSAIL_Report.pdf` | The 3-page report |
| `requirements.txt` | Python libraries needed |
| `saved_models/` | Trained models (`.pkl` files) |
| `results/` | Result tables (CSV) |
| `figures/` | Charts |

## How to Run

1. Open a terminal in the project folder.
2. Install the libraries: `pip install -r requirements.txt`
3. Open the notebook in Jupyter and choose **Restart and Run All**. It takes a few minutes.

The notebook creates `saved_models/`, `results/` and `figures/` if they are missing.

## Models

| Task | Models compared | Best model | Saved file |
|---|---|---|---|
| Animal diagnosis | Logistic Regression, Decision Tree, Random Forest, Gradient Boosting | Random Forest | `saved_models/animals_best_model.pkl` |
| Patient diagnosis | The same four | Logistic Regression | `saved_models/patients_best_model.pkl` |
| Outbreak prediction | Poisson, Ridge, Random Forest Regressor | Random Forest Regressor | `saved_models/outbreak_best_model.pkl` |

The other tuned models are saved too, for example `saved_models/animals_random_forest.pkl`.

## Results

Scores on data the models never saw during training.

**Animal diagnosis (918 test records)**

| | Recall | Precision | F1 | Specificity |
|---|---|---|---|---|
| Baseline (always "suspicious") | 1.000 | 0.796 | 0.887 | 0.000 |
| Random Forest | 0.948 | 0.908 | 0.928 | 0.626 |

**Patient diagnosis (1,417 test records)**

| | Recall | Precision | F1 | Specificity |
|---|---|---|---|---|
| Baseline (always "suspicious") | 1.000 | 0.637 | 0.778 | 0.000 |
| Logistic Regression | 0.874 | 0.846 | 0.860 | 0.722 |

**Outbreak prediction (204 test records, from 1 September 2013)**

| | MAE | RMSE |
|---|---|---|
| Baseline: overall average | 1.664 | 2.639 |
| Baseline: ward average | 1.587 | 2.669 |
| Random Forest Regressor | 1.544 | 2.561 |

The models beat the baselines on F1, precision and specificity. The baseline's recall of 1.0 comes only from calling every case suspicious. The four classifiers score almost the same, and the forecast improves on its baseline by only about 3%.

## Leakage Check

I also tested columns that are only known later in the process. They were left out of the final models, because an early prediction could not use them.

- **Animals:** adding `ANIMAL_OUTCOME` changed the F1-score from 0.928 to 0.933.
- **Patients:** adding `animal_alive` and `PEP_RECOMMENDED` raised the ROC-AUC from 0.808 to 0.875.

## Use a Saved Model

Open Python inside the project folder, so it can find the model files.

```python
import pickle
import pandas as pd

with open("saved_models/animals_best_model.pkl", "rb") as f:
    model = pickle.load(f)

new_case = pd.DataFrame([{
    "NO_OF_PEOPLE_BITTEN_REPEAT_COUNT": 1, "LFT_result": 1, "reason_for_report": 1,
    "victim_environment": 1, "animal_environment": 0}])[model.feature_names]

print(model.predict(new_case))        # 1 = suspicious, 0 = healthy
print(model.predict_proba(new_case))  # chance of each class
```

## Limitations

- The labels come from field assessments, not laboratory tests.
- The models use only a few inputs. The five animal inputs form only 39 different patterns, which limits every model.
- The outbreak file has 1,019 records, with few after 2017.

## Author

Ezra Ndinya Ogechi, 29 December 2026

**Security warning:** only load `.pkl` files you trust. A pickle file can run code when it is opened.

# Heart Failure Prediction, Classification Assignment

## Overview
This project builds a complete, beginner-friendly machine learning classification
pipeline to predict **`DEATH_EVENT`** (whether a heart failure patient survives or dies)
using their clinical record data (`heart_failure_clinical_records_dataset.csv`, 299 rows,
13 columns).

## Files
| File | Description |
|---|---|
| `SMIT Heart_Failure_Classification_Assignment - MFQ.ipynb` | Complete, fully-executed, heavily-commented Jupyter Notebook |
| `heart_failure_clinical_records_dataset.csv` | Dataset used |
| `README.md` | This file |

## Dataset
Features: `age`, `anaemia`, `creatinine_phosphokinase`, `diabetes`, `ejection_fraction`,
`high_blood_pressure`, `platelets`, `serum_creatinine`, `serum_sodium`, `sex`, `smoking`,
`time`.
Target: `DEATH_EVENT` (0 = survived, 1 = died).

## Workflow / Steps Performed
1. **Load & Explore** shape, dtypes, summary statistics.
2. **Missing Values** checked with `isnull().sum()`. Dataset had **zero missing values**.
3. **Encoding** checked column dtypes. All columns were already numeric, so **no
   encoding was required**.
4. **EDA** class distribution plot, correlation heatmap, correlation with target.
5. **Train/Test Split** 80/20 split, stratified on the target to keep class ratios
   consistent in both sets.
6. **Feature Scaling** `StandardScaler` fit on training data only, then applied to both
   train and test sets (avoids data leakage).
7. **Balancing the Dataset** the target was imbalanced (68% survived / 32% died, 203 vs
   96 patients), so **SMOTE** (Synthetic Minority Over-sampling Technique) was applied to
   the **training data only**, creating a 50/50 balanced training set. The test set was
   left untouched/imbalanced to reflect real-world class proportions.
8. **Model Training & Comparison** 7 classification models trained and evaluated:
   - Logistic Regression
   - K-Nearest Neighbors
   - Support Vector Machine (SVM)
   - Naive Bayes
   - Decision Tree
   - Random Forest
   - Gradient Boosting
9. **Metrics** Accuracy, Precision, Recall, F1-Score, full Classification Report, and
   Confusion Matrix computed for every model on the held-out test set.
10. **Best Model Selection** the model with the highest F1-Score was selected
    (Random Forest).
11. **Hyperparameter Tuning** `GridSearchCV` (5-fold cross-validation) used to tune
    Random Forest's `n_estimators`, `max_depth`, `min_samples_split`, and `min_samples_leaf`.
12. **Final Evaluation** Classification Report, Confusion Matrix, and a Before-vs-After
    Tuning comparison chart for the final model, plus feature importance.

## Results Summary (test set, before tuning)

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| Logistic Regression | 0.800 | 0.733 | 0.579 | 0.647 |
| K-Nearest Neighbors | 0.750 | 0.611 | 0.579 | 0.595 |
| Support Vector Machine | 0.733 | 0.588 | 0.526 | 0.556 |
| Naive Bayes | 0.750 | 0.625 | 0.526 | 0.571 |
| Decision Tree | 0.783 | 0.625 | 0.789 | 0.698 |
| Gradient Boosting | 0.800 | 0.667 | 0.737 | 0.700 |
| **Random Forest (best baseline)** | **0.817** | **0.722** | **0.684** | **0.703** |

**Best Model: Random Forest Classifier** (highest F1-Score among all 7 models tried).

### Hyperparameter Tuning Result
`GridSearchCV` found `n_estimators=200, max_depth=None, min_samples_split=10,
min_samples_leaf=4` as the best combination (cross-validation F1 ≈ 0.897). On the held-out
test set, the tuned model scored Accuracy 0.800 / F1 0.684, about the same as (slightly
below) the untuned baseline. **This is expected behavior on a small dataset (299 rows)** —
cross-validation score and a single test-set score can disagree a little due to the random
train/test split. Both the baseline and tuned Random Forest models still perform well overall.

### Most Important Predictors
`time` (follow-up period), `ejection_fraction`, and `serum_creatinine` were the strongest
predictors of `DEATH_EVENT`.

## How to Run
1. Ensure the CSV file is in the same folder as the notebook.
2. Install dependencies:
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn jupyter
   ```
3. Open and run all cells:
   ```bash
   jupyter notebook "SMIT Heart_Failure_Classification_Assignment - MFQ.ipynb"
   ```

## Notes / Possible Further Improvements
- Try more advanced models like XGBoost or LightGBM.
- Use `RepeatedStratifiedKFold` for a more stable performance estimate on this small dataset.
- Try `RandomizedSearchCV` or Bayesian optimization for a wider hyperparameter search.
- Collect more patient records — with only 299 rows, results can vary between random splits.
- Try feature selection to reduce overfitting risk.

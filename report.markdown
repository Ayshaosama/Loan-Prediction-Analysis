# Loan Prediction Analysis Report

## Dataset Description
The dataset used is the "Loan Prediction" dataset, containing information about loan applicants. It includes features such as `Gender`, `Married`, `Dependents`, `Education`, `Self_Employed`, `ApplicantIncome`, `CoapplicantIncome`, `LoanAmount`, `Loan_Amount_Term`, `Property_Area`, and `Loan_Status` (target variable). The dataset has missing values and categorical variables that require preprocessing. The target variable (`Loan_Status`) indicates whether a loan was approved (1) or not (0), and it appears to be imbalanced, with a higher proportion of approvals.

## Methodology
### Logistic Regression
Logistic Regression was used with different regularization techniques:
- **L1 (Lasso)**: Adds a penalty equal to the absolute value of coefficients to reduce overfitting.
- **L2 (Ridge)**: Adds a penalty equal to the square of coefficients.
- **ElasticNet**: Combines L1 and L2 penalties with a mixing parameter (`l1_ratio`).
The model was trained with `class_weight='balanced'` to handle data imbalance.

### Decision Tree
Decision Tree was trained with basic parameters (`max_depth=3`, `min_samples_split=5`) and tuned using GridSearchCV with parameters like `max_depth`, `min_samples_split`, `min_samples_leaf`, and `criterion` (`gini` or `entropy`). `class_weight='balanced'` was also applied.

### Regularization
Regularization was applied to prevent overfitting by penalizing large coefficients, with `C` controlling the strength (lower values increase regularization).

### GridSearchCV
GridSearchCV was used to tune hyperparameters by testing a grid of values (e.g., `C` from 0.001 to 100) with 5-fold cross-validation, optimizing for F1 score to balance precision and recall.

## Results and Analysis
- **Without GridSearchCV**: 
  - Logistic Regression (L1): Accuracy 0.7730, F1 Score 0.8444.
  - Logistic Regression (L2): Accuracy 0.7676, F1 Score 0.8401.
  - Logistic Regression (ElasticNet): Accuracy 0.7622, F1 Score 0.8358.
  - Decision Tree: Accuracy 0.7784, F1 Score 0.8520.
  - Decision Tree showed the highest initial F1 Score, likely due to high recall (0.9833).
- **After GridSearchCV**: 
  - Logistic Regression: Accuracy 0.7838, F1 Score 0.8551.
  - Decision Tree: Accuracy 0.7676, F1 Score 0.8390.
  - Logistic Regression improved with `C=0.1` and L1 penalty, achieving the highest F1 Score.
- **Visualizations**: Confusion matrices and bar plots confirmed Logistic Regression's better balance post-tuning, with fewer false negatives.
- The high recall across models suggests the dataset may be imbalanced, favoring the majority class.

## Conclusion
Logistic Regression after GridSearchCV performed better overall, with an F1 Score of 0.8551 compared to 0.8390 for Decision Tree. This is likely due to its ability to handle linear patterns in the data effectively with tuned regularization, especially given the balanced class weighting. Decision Tree, while initially competitive, struggled to improve with tuning, possibly due to the dataset's linear nature or limited depth. For this task, Logistic Regression is preferable for its interpretability and performance on this dataset.
# Credit Default Prediction: Comparing Five Machine Learning Models

Which model best predicts whether a credit card client will miss next month's payment, and which one would I actually recommend to a lender?

I compared five models on 30,000 clients using the same split, the same preprocessing and the same tuning budget for each, and judged them on lender-relevant metrics instead of accuracy.

## Problem
Predict `default payment next month` (1 = client defaulted, 0 = paid) from a client's credit limit, demographics, six months of repayment status, bill amounts and payment amounts. About 22% of clients default, so the classes are imbalanced. A model that always predicts "no default" would be about 78% accurate and catch no defaulters, so accuracy is not used to compare models.

## Data
*Default of Credit Card Clients*, UCI Machine Learning Repository (30,000 clients, 23 features, Taiwan, 2005).
Yeh, I. C., & Lien, C. H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications, 36*(2), 2473-2480.

The data file is not included in this repo. See "How to run" below.

## Approach
- Cleaning: removed 35 duplicate rows, dropped `ID`, and grouped undocumented `EDUCATION` and `MARRIAGE` codes into "other".
- One stratified 80/20 train/test split. The test set was used once, at the end.
- scikit-learn `Pipeline` with one-hot encoding for categorical features and scaling for numeric features, so scaling is learned only from training folds (no leakage).
- Models: Logistic Regression, KNN, Decision Tree, Random Forest, Gradient Boosting. Each tuned with the same budget (8 random-search draws, 5-fold stratified CV, optimising ROC-AUC). Class weighting was used where the model supports it.
- Decision threshold per model chosen from cross-validated predictions on the training set only (maximising F1).
- Metrics: ROC-AUC, PR-AUC, precision, recall, F1.

## Results (held-out test set, 5,993 clients)

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Gradient Boosting | 0.775 | 0.554 | 0.506 | 0.560 | 0.532 |
| Random Forest | 0.774 | 0.552 | 0.526 | 0.545 | 0.535 |
| Decision Tree | 0.755 | 0.517 | 0.519 | 0.524 | 0.522 |
| KNN | 0.747 | 0.513 | 0.520 | 0.505 | 0.512 |
| Logistic Regression | 0.719 | 0.503 | 0.534 | 0.468 | 0.499 |

The PR-AUC baseline for a random model is 0.221 (the default rate).

## Key findings
- **Gradient Boosting and Random Forest are statistically tied.** Their cross-validated ROC-AUC (0.787 vs 0.785) differs by far less than the fold-to-fold standard deviation (about 0.007 to 0.008). Both clearly beat the simpler models.
- **Logistic Regression ranked last.** Repayment history probably has non-linear effects that a linear model misses. I treated the repayment-status columns as numeric, so encoding them as categories is a follow-up test.
- **Last month's repayment status (`PAY_1`) is the dominant predictor**, ahead of credit limit and the most recent bill amount. Demographic columns barely register.
- **The best model is a screening tool, not a decision-maker.** At its tuned threshold, Gradient Boosting caught 743 of 1,326 defaulters (56%) and wrongly flagged 726 of 4,667 good clients (16%).
- **Trade-off:** the Decision Tree is only about 2 AUC points behind the ensembles and is far easier to explain, which matters in regulated lending.

## Limitations
- Taiwanese credit card data from 2005, not a modern digital lending portfolio.
- One dataset and one train/test split, so the model ranking may not hold elsewhere.
- The threshold maximises F1, which treats a missed default and a wrongly rejected good client as equally costly. A real lender would set it using actual costs.
- Even the best model misses about 44% of defaulters at this threshold.

## Next steps
Repeat the comparison on the *Give Me Some Credit* dataset, encode repayment status as categories for Logistic Regression, choose the threshold using a cost-based rule, add probability calibration, and explore SHAP for explanations.

## How to run
1. Download the dataset from the UCI Machine Learning Repository (search "Default of Credit Card Clients") and place the zip file in the same folder as the notebook.
2. Install the requirements: `pip install -r requirements.txt`
3. Open the notebook in Jupyter and run the cells top to bottom. The first cells unzip the data and save it as `credit_default.csv`. Random Forest and Gradient Boosting take a few minutes to tune.

## Related project
[UPI Spending Behaviour and Financial Awareness Analysis](https://github.com/maddlinerachell1210/upi-spending-behavior-analysis)

## Author
Maddline Rachell A, BCA student (graduating 2027), Stella Maris College (Autonomous), Chennai.
[LinkedIn](https://www.linkedin.com/in/maddline-rachell-7962b7326)

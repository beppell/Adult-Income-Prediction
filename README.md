# Adult Income Prediction

Binary classification task — predicting whether a person earns >$50K/year 
based on census data from the UCI Adult Dataset (~48K records).

## What I did
- Feature engineering: grouping, binning, encoding of 13 variables
- Built scikit-learn Pipelines with StandardScaler + OneHotEncoder
- Trained and tuned 4 models via GridSearchCV:
  - Random Forest
  - XGBoost
  - Neural Network (MLP)
  - Support Vector Machine (SVM)
- Compared model accuracy on a stratified 80/20 test split

## Tech
Python · pandas · scikit-learn · XGBoost · matplotlib · seaborn

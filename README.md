# Car Price Prediction

A practice project to predict used car selling prices using Linear Regression.

I built this to practice feature selection using correlation — removing useless features improved the R2 score from 0.60 to 0.80.

## What I learned

- Using corr() to find useful features
- Feature engineering — created Car_Age from Year column
- Removing low correlation features improves model performance

## Tech used

- Python
- Scikit-learn (Linear Regression, StandardScaler)
- Pandas, NumPy

## How to run

pip install pandas scikit-learn numpy
python car_price_prediction.py

Make sure car data.csv is in the same folder.

## Dataset

Car Price Prediction dataset from Kaggle.

## Result

R2 Score: 0.80 using Present_Price, Car_Age, and Driven_kms as features.

# House Rent Prediction in Dhaka City

Machine learning project that predicts the monthly rent of a flat in Dhaka from its location, area, bedrooms and bathrooms. The model is trained in Google Colab and served with a Streamlit web app.

## Dataset

`data/houserentdhaka.csv` has 28,800 listings with location, area (sqft), bedrooms, bathrooms and rent. After removing duplicate rows and extreme outliers, about 15,000 listings are used for modelling.

## Workflow

1. Data understanding and cleaning
2. Numerical analysis
3. Outlier handling (IQR)
4. Data visualization
5. Feature engineering
6. Feature selection
7. Train/test split
8. Model training and hyperparameter tuning (rent prediction)
9. Rent category classification (Low, Medium, High)
10. Evaluation: R2, MAE, RMSE, confusion matrix, class-wise accuracy, ROC curve and AUC
11. Saving the model and deploying with Streamlit

## Results

Rent prediction (test set):

| Model | R2 | MAE (Tk) | RMSE (Tk) |
|---|---|---|---|
| Linear Regression | 0.808 | 3,228 | 5,032 |
| Random Forest | 0.804 | 3,139 | 5,089 |
| Gradient Boosting | 0.805 | 3,243 | 5,072 |
| Random Forest (Tuned) | 0.809 | 3,140 | 5,021 |

Rent category classification: about 77% accuracy and 0.92 macro AUC.

## Project Structure

```
data/houserentdhaka.csv
House_Rent_Prediction_Dhaka.ipynb
models/rent_model.pkl
models/locations.pkl
app.py
requirements.txt
```

## Run the Notebook

1. Open `House_Rent_Prediction_Dhaka.ipynb` in Google Colab.
2. Upload `houserentdhaka.csv` to the Colab Files panel.
3. Run all cells. The last cell downloads `models.zip`.

## Run the App

```
pip install -r requirements.txt
streamlit run app.py
```

Extract `models.zip` into the project folder so that the `models` folder sits next to `app.py`.

## Tech Stack

Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Streamlit

# Medical Insurance Cost Prediction

This project predicts medical insurance costs using Machine Learning and Deep Learning models.

## Project Features
- Data preprocessing
- Feature engineering
- Random Forest Regression
- XGBoost Regression
- Deep Learning (ANN)
- Model comparison
- Streamlit deployment
- Hugging Face deployment

## Technologies
- Python
- Pandas
- Scikit-learn
- XGBoost
- TensorFlow / Keras
- Streamlit

## Models Performance

| Model | R2 Score |
|---|---|
| Random Forest | 0.936 |
| XGBoost | 0.889 |
| Deep Learning | 0.844 |

## Hugging Face Demo

https://huggingface.co/spaces/MSK34/MedicalInsuranceCostPrediction

## Project Structure

```text
Medical-Insurance-Cost-Prediction/
│
├── Medical Insurance Cost Prediction.ipynb
├── insurance.csv
├── requirements.txt
├── README.md
│
└── src/
    ├── app.py
    ├── insurance_rf_model.pkl
    ├── insurance_ann_model.h5
    ├── scaler.pkl
    └── feature_columns.pkl
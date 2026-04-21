🌧️ Rainfall Prediction using Machine Learning

📌 Overview

This project focuses on predicting rainfall using machine learning techniques based on historical weather data. It leverages environmental features such as temperature, humidity, and solar radiation to build an accurate regression model.

---

🎯 Objectives

- Predict rainfall values using past weather data
- Analyze feature importance and relationships
- Build a robust and generalizable ML model

---

🧠 Model Used

- HistGradientBoosting Regressor (from Scikit-learn)

---

📊 Model Performance

Metric| Training| Testing
R² Score| 0.98| 0.91
RMSE| 1.15| 3.44
MAE| 0.42| 0.95
MSE| 1.33| 11.86

📈 Interpretation

- The model explains 91% of the variance in rainfall data
- Slight overfitting observed but generalization is strong
- Low MAE indicates high prediction accuracy
- Higher RMSE suggests presence of some outliers

---

📂 Project Structure

rainfall_prediction_ml/
│── data/                # Dataset (not uploaded if large)
│── notebook.ipynb       # Jupyter notebook (if used)
│── main.py              # Training & evaluation script
│── model.pkl            # Saved trained model
│── requirements.txt     # Dependencies
│── README.md            # Project documentation

---

⚙️ Tech Stack

- Python
- Scikit-learn
- Pandas
- NumPy
- Matplotlib / Seaborn

---

🚀 How to Run

1. Clone the repository:

git clone https://github.com/your-username/rainfall_prediction_ml.git
cd rainfall_prediction_ml

2. Install dependencies:

pip install -r requirements.txt

3. Run the model:

python main.py

---

📊 Features Used

- Temperature (T2M, T2M_MAX, T2M_MIN)
- Humidity (RH2M)
- Solar Radiation (ALLSKY_SFC_SW_DWN, DNI)
- Precipitation Correction (PRECTOTCORR)
- Day of Year (DOY), Year

---

⚠️ Limitations

- Model performance may vary on unseen geographical regions
- Sensitive to outliers in data
- Requires proper preprocessing for best results

---

🔮 Future Improvements

- Hyperparameter tuning for better accuracy
- Outlier detection and removal
- Deployment using Streamlit or Flask
- Integration with real-time weather APIs

---

👨‍💻 Author

Achal Upadhyay 

---

⭐ If you found this useful, give it a star!

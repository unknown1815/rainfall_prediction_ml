import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor

print("🚀 FINAL MODEL RUNNING...")

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("dataset.csv", skiprows=20)
df.columns = df.columns.str.strip()

print("✅ Columns loaded:", df.columns.tolist())

# =========================
# CREATE DATE
# =========================
df['DATE'] = pd.to_datetime(df['YEAR'].astype(str), format='%Y') + \
             pd.to_timedelta(df['DOY'] - 1, unit='D')

# =========================
# CLEAN DATA
# =========================
df.replace(-999, np.nan, inplace=True)
df.fillna(df.mean(numeric_only=True), inplace=True)

# =========================
# FEATURE ENGINEERING
# =========================
df['SIN_DOY'] = np.sin(2 * np.pi * df['DOY'] / 365)
df['COS_DOY'] = np.cos(2 * np.pi * df['DOY'] / 365)

df['TEMP_RANGE'] = df['T2M_MAX'] - df['T2M_MIN']
df['HUMIDITY_TEMP'] = df['RH2M'] * df['T2M']

df['TEMP_HUMIDITY'] = df['T2M'] * df['RH2M']
df['HUMIDITY_WIND'] = df['RH2M'] * df['WS2M']
df['TEMP_WIND'] = df['T2M'] * df['WS2M']

# Lag features
df['rain_lag1'] = df['PRECTOTCORR'].shift(1)
df['rain_lag2'] = df['PRECTOTCORR'].shift(2)
df['rain_lag3'] = df['PRECTOTCORR'].shift(3)
df['rain_lag5'] = df['PRECTOTCORR'].shift(5)
df['rain_lag7'] = df['PRECTOTCORR'].shift(7)

# Rolling
df['rain_roll3'] = df['PRECTOTCORR'].rolling(3).mean()
df['rain_roll5'] = df['PRECTOTCORR'].rolling(5).mean()
df['rain_roll7'] = df['PRECTOTCORR'].rolling(7).mean()
df['rain_roll14'] = df['PRECTOTCORR'].rolling(14).mean()

df.dropna(inplace=True)

# =========================
# FEATURES
# =========================
features = [
    'ALLSKY_SFC_SW_DWN',
    'T2M', 'T2M_MIN', 'T2M_MAX',
    'QV2M', 'RH2M', 'WS2M', 'GWETTOP',
    'SIN_DOY', 'COS_DOY',
    'TEMP_RANGE',
    'TEMP_HUMIDITY', 'HUMIDITY_WIND', 'TEMP_WIND',
    'rain_lag1', 'rain_lag2', 'rain_lag3',
    'rain_lag5', 'rain_lag7',
    'rain_roll3', 'rain_roll5',
    'rain_roll7', 'rain_roll14'
]

# =========================
# SPLIT
# =========================
train_df = df[df['YEAR'] <= 2020]
test_df = df[df['YEAR'] > 2020]

X_train = train_df[features]
X_test = test_df[features]

y_train = np.log1p(train_df['PRECTOTCORR'])
y_actual = test_df['PRECTOTCORR']

# =========================
# SCALING
# =========================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =========================
# MODEL
# =========================
model = HistGradientBoostingRegressor(
    max_iter=900,
    learning_rate=0.015,
    max_depth=14,
    min_samples_leaf=10,
    l2_regularization=0.2,
    random_state=42
)

model.fit(X_train, y_train)

# =========================
# PREDICTION
# =========================
y_pred = np.expm1(model.predict(X_test))
y_pred = np.clip(y_pred, 0, None)

# =========================
# METRICS
# =========================
r2 = r2_score(y_actual, y_pred)
rmse = np.sqrt(mean_squared_error(y_actual, y_pred))
mae = mean_absolute_error(y_actual, y_pred)
mse = mean_squared_error(y_actual, y_pred)

# Train metrics (for table)
train_pred = np.expm1(model.predict(X_train))

r2_train = r2_score(np.expm1(y_train), train_pred)
rmse_train = np.sqrt(mean_squared_error(np.expm1(y_train), train_pred))
mae_train = mean_absolute_error(np.expm1(y_train), train_pred)
mse_train = mean_squared_error(np.expm1(y_train), train_pred)

print("\n===== FINAL RESULTS =====")
print(f"R² Score : {r2:.3f}")
print(f"RMSE     : {rmse:.2f}")
print(f"MAE      : {mae:.2f}")
print(f"MSE      : {mse:.2f}")

# =========================
# 1. TABLE COMPARISON
# =========================
comparison_table = pd.DataFrame({
    "Model": ["HistGradientBoosting"],
    "R² Score (Train)": [round(r2_train, 2)],
    "R² Score (Test)": [round(r2, 2)],
    "RMSE (Train)": [round(rmse_train, 2)],
    "RMSE (Test)": [round(rmse, 2)],
    "MAE (Train)": [round(mae_train, 2)],
    "MAE (Test)": [round(mae, 2)],
    "MSE (Train)": [round(mse_train, 2)],
    "MSE (Test)": [round(mse, 2)]
})

print("\n===== TABLE COMPARISON =====")
print(comparison_table.to_string(index=False))

# =========================
# 2. PERFORMANCE TABLE
# =========================
performance_table = pd.DataFrame({
    "Best ML Model": ["HistGradientBoosting"] * 4,
    "Metric": ["R² Score", "RMSE", "MAE", "MSE"],
    "Training Set": [round(r2_train, 2), round(rmse_train, 2),
                     round(mae_train, 2), round(mse_train, 2)],
    "Test Set": [round(r2, 2), round(rmse, 2),
                 round(mae, 2), round(mse, 2)]
})

print("\n===== PERFORMANCE INDICATORS =====")
print(performance_table.to_string(index=False))

# =========================
# 3. PREDICTION TABLE
# =========================
prediction_table = pd.DataFrame({
    "Date": test_df['DATE'].dt.strftime('%d-%m-%Y'),
    "Actual Rainfall (mm) (Unseen data)": y_actual.values,
    "Predicted Rainfall (mm) (by best model)": np.round(y_pred, 2)
})

print("\n===== PREDICTION TABLE =====")
print(prediction_table.head(15).to_string(index=False))

# =========================
# SAVE TABLES (FOR REPORT)
# =========================
comparison_table.to_csv("table_comparison.csv", index=False)
performance_table.to_csv("performance_table.csv", index=False)
prediction_table.to_csv("prediction_table.csv", index=False)

# =========================
# PLOTS
# =========================
plt.figure(figsize=(12,4))
plt.plot(y_actual.values[:50], label="Actual")
plt.plot(y_pred[:50], label="Predicted")
plt.legend()
plt.title("Actual vs Predicted")
plt.grid()
plt.show()

plt.figure(figsize=(6,6))
plt.scatter(y_actual, y_pred)
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Scatter Plot")
plt.grid()
plt.show()

residuals = y_actual - y_pred
plt.figure(figsize=(12,4))
plt.scatter(range(len(residuals)), residuals)
plt.axhline(0)
plt.title("Residual Plot")
plt.grid()
plt.show()

# =========================
# SAVE MODEL
# =========================
pickle.dump(model, open("rainfall_model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))

print("\n✅ Model, tables, and outputs saved successfully!")
# !pip install pmdarima
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint
from sklearn.metrics import mean_squared_error, mean_absolute_error
from pmdarima import auto_arima
import warnings
import streamlit as st

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

# ==========================================
# 1. METRIC CALCULATION FUNCTIONS
# ==========================================
def calculate_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    # Handle division by zero for MAPE
    y_true_safe = np.where(y_true == 0, 1e-6, y_true)
    mape = np.mean(np.abs((y_true - y_pred) / y_true_safe)) * 100
    return mse, rmse, mae, mape

# ==========================================
# 2. SEIRM MODEL (The "Epi-Informed" Part)
# ==========================================
def seirm_deriv(y, t, params):
    S, E, I, R, M = y
    Pi, beta, theta, lam, rho, alpha, gamma, eta, eta0, mu, sigma = params

    force_of_infection = beta * (I + theta * M) * S
    treatment_rate = (rho * I) / (1 + alpha * I)

    dSdt = Pi - force_of_infection - mu * S
    dEdt = force_of_infection - (lam + mu) * E
    dIdt = lam * E - treatment_rate - (gamma + mu + sigma) * I
    dRdt = treatment_rate + gamma * I - mu * R
    dMdt = eta * I - eta0 * M

    return [dSdt, dEdt, dIdt, dRdt, dMdt]

def generate_seirm_covariates(total_days):
    # Parameters provided in your first prompt
    Pi    = 4.4101
    beta  = 0.00002
    theta = 0.1430
    lam   = 0.0332
    rho   = 0.5218
    alpha = 0.0001
    gamma = 0.0825
    eta   = 0.0032
    eta0  = 0.1
    mu    = 0.000035
    sigma = 0.0

    params = [Pi, beta, theta, lam, rho, alpha, gamma, eta, eta0, mu, sigma]

    # Initial Conditions (Estimated for illustration)
    # Note: These generate the SHAPE of the curve. The ARIMA model will
    # learn the coefficient to scale this shape to the actual Case numbers.
    S0, E0, I0, R0, M0 = 120000.0, 100.0, 50.0, 0.0, 500.0
    y0 = [S0, E0, I0, R0, M0]

    t = np.linspace(0, total_days, total_days)
    solution = odeint(seirm_deriv, y0, t, args=(params,))
    S, E, I, R, M = solution.T

    return I  # We return the Infected curve to be used as a feature

# ==========================================
# 3. MAIN PIPELINE
# ==========================================

# --- A. Load and Preprocess Data ---
try:
    df = pd.read_csv('./data-table.csv')
except FileNotFoundError:
    print("Error: File '/content/data-table.csv' not found.")
    # Creating dummy data for demonstration if file is missing
    dates = pd.date_range(start='2022-05-10', periods=300)
    data = {'Epi_date_v3': dates, 'Cases': np.abs(np.random.normal(150, 50, 300)).astype(int)}
    df = pd.DataFrame(data)

# Fix Dates: Handle mixed formats (hyphens and slashes)
df['Epi_date_v3'] = pd.to_datetime(df['Epi_date_v3'], format='mixed', dayfirst=False)
df = df.sort_values('Epi_date_v3')

# Filter Data Range: June 1, 2022 to Feb 25, 2023 (As per case study text)
start_date = pd.to_datetime('2022-06-01')
end_date = pd.to_datetime('2023-02-25')
mask = (df['Epi_date_v3'] >= start_date) & (df['Epi_date_v3'] <= end_date)
df_filtered = df.loc[mask].copy().reset_index(drop=True)

# Define Split Point: Dec 17, 2022 (Training ends)
split_date = pd.to_datetime('2022-12-17')

train_df = df_filtered[df_filtered['Epi_date_v3'] <= split_date]
test_df = df_filtered[df_filtered['Epi_date_v3'] > split_date]

n_total = len(df_filtered)
n_train = len(train_df)
n_test = len(test_df)

print(f"Total Data Points: {n_total}")
print(f"Training Points (June 1 - Dec 17): {n_train}")
print(f"Testing Points (Dec 18 - Feb 25): {n_test}")

# --- B. Generate SEIRM Covariates ---
# We generate the I(t) curve for the exact duration of the filtered data
seirm_I = generate_seirm_covariates(n_total)

# Reshape for sklearn/arima
exog_total = seirm_I.reshape(-1, 1)
exog_train = exog_total[:n_train]
exog_test = exog_total[n_train:]

y_train = train_df['Cases'].values
y_test = test_df['Cases'].values

# --- C. Train EI-ARIMA Model ---
# The user specified EI-ARIMA(1,0,0,1).
# We use auto_arima but guide it towards (1,0,0) as a starting point.
print("\nTraining EI-ARIMA Model...")

model = auto_arima(
    y=y_train,
    X=exog_train,           # The SEIRM covariate
    start_p=1, max_p=3,
    d=0,                    # Stationary as per ADF test text
    start_q=0, max_q=3,
    seasonal=False,         # Text didn't explicitly specify seasonal order P,D,Q
    stepwise=True,
    suppress_warnings=True,
    error_action='ignore',
    trace=True
)

print(f"\nBest Model Selected: {model.order}")

# --- D. Forecasting ---
# 1. In-sample fitted values (for Training Plot)
fitted_values = model.predict_in_sample(X=exog_train)

# 2. Out-of-sample forecast (for Test Plot)
forecast_values = model.predict(n_periods=n_test, X=exog_test)

# --- E. Metrics ---
mse, rmse, mae, mape = calculate_metrics(y_test, forecast_values)

print("\n--- Model Performance (Test Data) ---")
print(f"MSE:  {mse:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"MAE:  {mae:.4f}")
print(f"MAPE: {mape:.2f}%")

# ==========================================
# 4. VISUALIZATION (Replicating Fig 11)
# ==========================================
plt.figure(figsize=(16, 6))

# --- Left Plot: Training Data ---
plt.subplot(1, 2, 1)
# Ground Truth
plt.plot(train_df['Epi_date_v3'], y_train, 'o:', color='lime', label='Ground Truth Training data', markersize=4)
# Fitted Values (ARIMA)
# I_train is the SEIRM I(t) for the training period
I_train = seirm_I[:n_train]
Y_train = train_df['Cases'].values

# Calculate the optimal proportionality factor (beta_opt) using the Least Squares formula
beta_opt = np.sum(Y_train * I_train) / np.sum(I_train**2)

# Apply the optimal factor to get the scaled SEIRM curve
seirm_train_scaled = I_train * beta_opt
# --- End of Scaling Correction ---

plt.plot(train_df['Epi_date_v3'], seirm_train_scaled, '--', color='orange', linewidth=2, label='Model Predicted Value (SEIRM Curve)')
# ... rest of the plotting code ...
# Note: SEIRM I(t) raw values might be different scale, so we use a secondary axis or normalize for visualization
# if we strictly want to match the "blue line" concept.
# However, the user image implies the blue line is "EI-ARIMA fitted value".
# Let's plot the Fitted value as the main line.
plt.plot(train_df['Epi_date_v3'], fitted_values, '-', color='blue', linewidth=1, alpha=0.7, label='EI-ARIMA fitted value')

plt.title('EI-ARIMA - Training Data')
plt.xlabel('Date')
plt.ylabel('Mpox cases')
plt.legend(loc='upper right')
plt.grid(True, alpha=0.3)

# --- Right Plot: Test Data Forecast ---
plt.subplot(1, 2, 2)
# Ground Truth
plt.plot(test_df['Epi_date_v3'], y_test, 'o:', color='lime', label='Ground Truth Test data', markersize=4)
# Model Prediction (Repeated in legend of original image, likely same line)





I_test = seirm_I[n_train:] # Get the test portion of the SEIRM curve
seirm_test_scaled = I_test * beta_opt
plt.plot(test_df['Epi_date_v3'], seirm_test_scaled, '--', color='gold', linewidth=2, label='Model Predicted Value')
# Forecast Line
plt.plot(test_df['Epi_date_v3'], forecast_values, '-', color='orangered', linewidth=2, label='EI-ARIMA Forecast value')

plt.title('EI-ARIMA - Test Data Forecast')
plt.xlabel('Date')
plt.ylabel('Mpox Cases')
plt.legend(loc='upper right')
plt.grid(True, alpha=0.3)

# Display Metrics on Plot
metrics_text = f"RMSE: {rmse:.2f}\nMAE: {mae:.2f}\nMAPE: {mape:.2f}%"
plt.gcf().text(0.92, 0.5, metrics_text, fontsize=12, bbox=dict(facecolor='white', alpha=0.8))

plt.tight_layout()
plt.show()

st.pyplot(plt)

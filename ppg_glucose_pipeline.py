# ppg_glucose_pipeline.py

import os
import pandas as pd
import numpy as np
import scipy.io
from scipy.signal import find_peaks, butter, filtfilt, welch
from numpy.fft import rfft, rfftfreq
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import xgboost as xgb
import lightgbm as lgb
from sklearn.neural_network import MLPRegressor
import joblib
import matplotlib.pyplot as plt

# --- Feature Extraction ---

def extract_features(sig, fs=1000, age=25, gender='Male', height=170, weight=65):
    # Preprocessing
    sig = sig - np.mean(sig)
    b, a = butter(3, [0.5 / (fs / 2), 8 / (fs / 2)], btype='bandpass')
    sig_filtered = filtfilt(b, a, sig)

    # Basic statistics
    mean = np.mean(sig_filtered)
    std = np.std(sig_filtered)
    mx = np.max(sig_filtered)
    mn = np.min(sig_filtered)
    range_val = mx - mn
    skewness = np.mean((sig_filtered - mean) ** 3) / (std ** 3)
    kurtosis = np.mean((sig_filtered - mean) ** 4) / (std ** 4)

    # Peak detection and analysis
    peaks, props = find_peaks(sig_filtered, height=0, distance=500)
    peak_vals = props['peak_heights'] if 'peak_heights' in props else sig_filtered[peaks]
    count = len(peak_vals)
    height_mean = np.mean(peak_vals) if count > 0 else 0
    height_std = np.std(peak_vals) if count > 0 else 0

    # Intervals analysis
    intervals = np.diff(peaks) if count > 1 else np.array([0])
    int_mean = np.mean(intervals)
    int_std = np.std(intervals)
    int_min, int_max = np.min(intervals), np.max(intervals)
    int_range = int_max - int_min

    # Frequency domain features
    xf = rfftfreq(len(sig_filtered), 1/fs)
    yf = np.abs(rfft(sig_filtered))
    yf[0] = 0
    freq_max = xf[np.argmax(yf)]
    freq_ratio = np.max(yf) / np.sum(yf)

    # Power spectral density
    freqs, psd = welch(sig_filtered, fs=fs, nperseg=1024)
    psd_peak_freq = freqs[np.argmax(psd)]
    psd_mean = np.mean(psd)
    psd_std = np.std(psd)

    # Heart rate variability features
    if count > 1:
        nn_intervals = intervals[intervals > 500]  # Normal-to-normal intervals
        sdnn = np.std(nn_intervals) if len(nn_intervals) > 0 else 0
        rmssd = np.sqrt(np.mean(np.diff(nn_intervals) ** 2)) if len(nn_intervals) > 1 else 0
    else:
        sdnn = 0
        rmssd = 0

    return pd.DataFrame([{
        # Time domain features
        'mean': mean, 'std': std, 'min': mn, 'max': mx, 'range': range_val,
        'skewness': skewness, 'kurtosis': kurtosis,
        
        # Peak features
        'peak_count': count, 'peak_mean': height_mean, 'peak_std': height_std,
        
        # Interval features
        'interval_mean': int_mean, 'interval_std': int_std,
        'interval_min': int_min, 'interval_max': int_max, 'interval_range': int_range,
        
        # Frequency domain features
        'freq_max': freq_max, 'freq_ratio': freq_ratio,
        'psd_peak_freq': psd_peak_freq, 'psd_mean': psd_mean, 'psd_std': psd_std,
        
        # HRV features
        'sdnn': sdnn, 'rmssd': rmssd,
        
        # Demographic features
        'age': age, 'gender': 1 if gender == 'Male' else 0,
        'height': height, 'weight': weight,
        'bmi': weight / ((height/100) ** 2)  # Added BMI
    }])

# --- Data Loading ---

def load_dataset(labels_dir, rawdata_dir):
    features, targets = [], []

    for filename in os.listdir(labels_dir):
        if filename.endswith(".csv"):
            label_path = os.path.join(labels_dir, filename)
            df = pd.read_csv(label_path)
            glucose = float(df['Glucose'][0])

            # Try to load signal from .mat file first
            mat_filename = filename.replace(".csv", ".mat")
            mat_path = os.path.join(rawdata_dir, mat_filename)
            
            # If .mat file doesn't exist, try .csv file
            if not os.path.exists(mat_path):
                csv_filename = filename.replace("label_", "signal_")
                csv_path = os.path.join(rawdata_dir, csv_filename)
                if not os.path.exists(csv_path):
                    print(f"Warning: No signal file found for {filename}")
                    continue
                sig = pd.read_csv(csv_path).values.flatten()
            else:
                mat_data = scipy.io.loadmat(mat_path)
                sig = mat_data['signal'].flatten()

            feat = extract_features(sig)
            features.append(feat)
            targets.append(glucose)

    if not features:
        raise ValueError("No valid data files found!")

    X = pd.concat(features)
    y = np.array(targets)
    return X, y

# --- Model Training ---

def train_and_save_model(X, y, model_path='glucose_model.pkl'):
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Initialize models
    models = {
        'rf': Pipeline([
            ('scaler', StandardScaler()),
            ('regressor', RandomForestRegressor(
                n_estimators=200,
                max_depth=None,
                min_samples_split=2,
                min_samples_leaf=4,
                random_state=42
            ))
        ]),
        'xgb': Pipeline([
            ('scaler', StandardScaler()),
            ('regressor', xgb.XGBRegressor(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42
            ))
        ]),
        'lgb': Pipeline([
            ('scaler', StandardScaler()),
            ('regressor', lgb.LGBMRegressor(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42
            ))
        ]),
        'nn': Pipeline([
            ('scaler', StandardScaler()),
            ('regressor', MLPRegressor(
                hidden_layer_sizes=(100, 50),
                activation='relu',
                solver='adam',
                max_iter=1000,
                random_state=42
            ))
        ])
    }
    
    # Train individual models
    print("Training individual models...")
    individual_predictions = {}
    individual_scores = {}
    
    for name, model in models.items():
        print(f"\nTraining {name.upper()} model...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        individual_scores[name] = {
            'RMSE': rmse,
            'MAE': mae,
            'R2': r2
        }
        individual_predictions[name] = y_pred
        
        print(f"{name.upper()} Performance:")
        print(f"RMSE: {rmse:.2f}")
        print(f"MAE: {mae:.2f}")
        print(f"R²: {r2:.2f}")
    
    # Create ensemble model
    print("\nCreating ensemble model...")
    ensemble = VotingRegressor([
        ('rf', models['rf'].named_steps['regressor']),
        ('xgb', models['xgb'].named_steps['regressor']),
        ('lgb', models['lgb'].named_steps['regressor']),
        ('nn', models['nn'].named_steps['regressor'])
    ])
    
    # Train ensemble
    ensemble.fit(X_train, y_train)
    y_pred_ensemble = ensemble.predict(X_test)
    
    # Calculate ensemble metrics
    rmse_ensemble = np.sqrt(mean_squared_error(y_test, y_pred_ensemble))
    mae_ensemble = mean_absolute_error(y_test, y_pred_ensemble)
    r2_ensemble = r2_score(y_test, y_pred_ensemble)
    
    print("\nEnsemble Model Performance:")
    print(f"RMSE: {rmse_ensemble:.2f}")
    print(f"MAE: {mae_ensemble:.2f}")
    print(f"R²: {r2_ensemble:.2f}")
    
    # Plot comparison of model performances
    plt.figure(figsize=(12, 6))
    
    # RMSE comparison
    plt.subplot(1, 3, 1)
    rmse_scores = [scores['RMSE'] for scores in individual_scores.values()]
    plt.bar(individual_scores.keys(), rmse_scores)
    plt.axhline(y=rmse_ensemble, color='r', linestyle='--', label='Ensemble')
    plt.title('RMSE Comparison')
    plt.xticks(rotation=45)
    
    # MAE comparison
    plt.subplot(1, 3, 2)
    mae_scores = [scores['MAE'] for scores in individual_scores.values()]
    plt.bar(individual_scores.keys(), mae_scores)
    plt.axhline(y=mae_ensemble, color='r', linestyle='--', label='Ensemble')
    plt.title('MAE Comparison')
    plt.xticks(rotation=45)
    
    # R² comparison
    plt.subplot(1, 3, 3)
    r2_scores = [scores['R2'] for scores in individual_scores.values()]
    plt.bar(individual_scores.keys(), r2_scores)
    plt.axhline(y=r2_ensemble, color='r', linestyle='--', label='Ensemble')
    plt.title('R² Comparison')
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    plt.savefig('model_comparison.png')
    
    # Save the best performing model
    best_model_name = min(individual_scores.items(), key=lambda x: x[1]['RMSE'])[0]
    best_model = models[best_model_name]
    
    if rmse_ensemble < individual_scores[best_model_name]['RMSE']:
        print("\nSaving ensemble model as it performed best")
        joblib.dump(ensemble, model_path)
    else:
        print(f"\nSaving {best_model_name.upper()} model as it performed best")
        joblib.dump(best_model, model_path)
    
    print(f"Model saved to {model_path}")

# --- Run Everything ---

if __name__ == "__main__":
    labels_dir = os.path.join("PPG_Dataset", "Labels")
    rawdata_dir = os.path.join("PPG_Dataset", "RawData")
    
    try:
        X, y = load_dataset(labels_dir, rawdata_dir)
        train_and_save_model(X, y)
    except Exception as e:
        print(f"Error: {str(e)}")

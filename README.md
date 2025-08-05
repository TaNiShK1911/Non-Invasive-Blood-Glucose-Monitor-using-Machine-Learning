# PPG Glucose Predictor 🫀

A machine learning application that predicts blood glucose levels from Photoplethysmography (PPG) signals using advanced signal processing and ensemble learning techniques.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
- [Model Architecture](#model-architecture)
- [Signal Processing](#signal-processing)
- [Dataset](#dataset)
- [API Documentation](#api-documentation)
- [Contributing](#contributing)
- [License](#license)

## 🎯 Overview

This project implements a non-invasive glucose monitoring system using PPG signals. The system extracts various features from PPG signals including time-domain, frequency-domain, and heart rate variability features to predict blood glucose levels.

### Key Components

- **Signal Processing**: Advanced filtering and feature extraction from PPG signals
- **Machine Learning**: Ensemble model combining Random Forest, XGBoost, and LightGBM
- **Web Interface**: Streamlit-based interactive application
- **Real-time Analysis**: Comprehensive signal visualization and analysis

## ✨ Features

### Signal Analysis
- **Time Domain Analysis**: Raw signal visualization with statistical metrics
- **Frequency Domain Analysis**: Power spectral density and frequency components
- **Peak Detection**: Automatic peak detection with heart rate analysis
- **Signal Quality Assessment**: Distribution analysis and autocorrelation

### Machine Learning
- **Ensemble Learning**: Combines multiple algorithms for robust predictions
- **Feature Engineering**: 26 comprehensive features from PPG signals
- **Model Persistence**: Pre-trained models for immediate use
- **Feature Importance**: Analysis of most influential features

### User Interface
- **Interactive Upload**: Support for CSV, MAT, TXT, and GTL files
- **Real-time Visualization**: Multiple plot types for signal analysis
- **User Demographics**: Age, gender, height, and weight integration
- **Prediction Display**: Glucose level predictions with confidence indicators

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/ppg-glucose-predictor.git
   cd ppg-glucose-predictor
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**
   ```bash
   streamlit run app.py
   ```

## 📖 Usage

### Web Application

1. **Start the application**
   ```bash
   streamlit run app.py
   ```

2. **Upload PPG Signal**
   - Supported formats: CSV, MAT, TXT, GTL
   - Ensure signal is in the correct format (time, amplitude)

3. **Enter User Information**
   - Age, gender, height, and weight
   - These parameters influence feature extraction

4. **View Results**
   - Signal analysis plots
   - Peak detection analysis
   - Glucose level prediction
   - Feature importance ranking

### File Format Requirements

#### CSV/TXT/GTL Files
```
time,amplitude
0.000,-0.0282702
0.0005,5.46592
0.001,5.32237
...
```

#### MAT Files
- Should contain signal data in variables: 'signal', 'data', or 'ppg'
- Signal should be a 1D array

### Command Line Usage

```python
from ppg_glucose_pipeline import extract_features, load_model
import numpy as np

# Load signal
signal = np.loadtxt('your_signal.csv', delimiter=',')

# Extract features
features = extract_features(signal, age=25, gender='Male', height=170, weight=65)

# Load model and predict
model = load_model()
prediction = model.predict(features)[0]
print(f"Predicted glucose level: {prediction:.1f} mg/dL")
```

## 🧠 Model Architecture

### Ensemble Model
The system uses a voting regressor combining:
- **Random Forest**: Robust to outliers and noise
- **XGBoost**: Gradient boosting with regularization
- **LightGBM**: Fast gradient boosting with categorical support

### Feature Engineering
26 comprehensive features extracted from PPG signals:

#### Time Domain Features
- Mean, standard deviation, min, max, range
- Skewness and kurtosis
- Peak count, mean, and standard deviation

#### Frequency Domain Features
- Maximum frequency and frequency ratio
- Power spectral density statistics
- Peak frequency analysis

#### Heart Rate Variability Features
- SDNN (Standard deviation of NN intervals)
- RMSSD (Root mean square of successive differences)

#### Demographic Features
- Age, gender, height, weight
- BMI calculation

### Signal Processing Pipeline
1. **Preprocessing**: DC offset removal and bandpass filtering
2. **Feature Extraction**: Multi-domain feature calculation
3. **Scaling**: StandardScaler for feature normalization
4. **Prediction**: Ensemble model prediction

## 📊 Signal Processing

### Filtering
- **Bandpass Filter**: 0.5-8 Hz range for PPG signals
- **Butterworth Filter**: 3rd order, zero-phase filtering
- **Sampling Rate**: 1000 Hz assumed

### Peak Detection
- **Algorithm**: scipy.signal.find_peaks
- **Parameters**: Height > 0, minimum distance 500 samples
- **Validation**: Normal-to-normal interval analysis

### Quality Assessment
- **Signal Length**: Minimum 1000 samples
- **Amplitude Range**: Non-zero variance required
- **Peak Detection**: Valid peak intervals

## 📁 Dataset

### Structure
```
PPG_Dataset/
├── Labels/          # Glucose level annotations
├── RawData/         # PPG signal files
└── Figures/         # Generated visualizations
```

### Data Format
- **Labels**: CSV files with glucose values
- **Signals**: MAT or CSV files with time series data
- **Annotations**: Corresponding label and signal files

### Data Requirements
- **Signal Length**: Minimum 10 seconds at 1000 Hz
- **Quality**: Clean PPG signals with visible peaks
- **Format**: Consistent time-amplitude pairs

## 🔧 API Documentation

### Core Functions

#### `extract_features(signal, age, gender, height, weight)`
Extract comprehensive features from PPG signal.

**Parameters:**
- `signal` (np.array): PPG signal data
- `age` (int): User age
- `gender` (str): 'Male' or 'Female'
- `height` (float): Height in cm
- `weight` (float): Weight in kg

**Returns:**
- `pd.DataFrame`: Feature vector with 26 features

#### `load_model()`
Load the trained ensemble model.

**Returns:**
- `sklearn.pipeline.Pipeline`: Trained model with scaler and regressor

#### `process_uploaded_file(uploaded_file)`
Process uploaded file and extract signal.

**Parameters:**
- `uploaded_file`: Streamlit uploaded file object

**Returns:**
- `np.array`: Processed signal data

### Visualization Functions

#### `plot_signal_analysis(signal, fs=1000)`
Create comprehensive signal analysis plots.

#### `plot_peak_analysis(signal, fs=1000)`
Create peak detection and heart rate analysis plots.

## 🤝 Contributing

We welcome contributions! Please follow these steps:

1. **Fork the repository**
2. **Create a feature branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```
3. **Make your changes**
4. **Add tests** for new functionality
5. **Commit your changes**
   ```bash
   git commit -m "Add: description of changes"
   ```
6. **Push to the branch**
   ```bash
   git push origin feature/your-feature-name
   ```
7. **Create a Pull Request**

### Development Setup

```bash
# Clone and setup development environment
git clone https://github.com/yourusername/ppg-glucose-predictor.git
cd ppg-glucose-predictor
pip install -r requirements.txt
pip install -r requirements-dev.txt  # For development dependencies
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Dataset**: PPG dataset contributors
- **Libraries**: scikit-learn, scipy, streamlit, matplotlib
- **Research**: PPG-based glucose monitoring literature

## 📞 Support

For questions and support:
- **Issues**: [GitHub Issues](https://github.com/yourusername/ppg-glucose-predictor/issues)
- **Email**: your.email@example.com
- **Documentation**: [Wiki](https://github.com/yourusername/ppg-glucose-predictor/wiki)

---

**Note**: This is a research prototype. For medical applications, consult healthcare professionals and validate with clinical data. 
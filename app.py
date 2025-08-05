# app.py

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from ppg_glucose_pipeline import extract_features
import scipy.io
import io
import traceback
from scipy.signal import butter, filtfilt
from scipy.signal import welch
from scipy.signal import find_peaks

# Set page config
st.set_page_config(
    page_title="PPG Glucose Predictor",
    page_icon="🫀",
    layout="wide"
)

# Load the trained model
@st.cache_resource
def load_model():
    try:
        model = joblib.load('glucose_model.pkl')
        st.success("Model loaded successfully!")
        # Print model type and parameters
        st.write("Model type:", type(model).__name__)
        if hasattr(model, 'named_steps'):
            st.write("Pipeline steps:", list(model.named_steps.keys()))
            # Print regressor type
            if 'regressor' in model.named_steps:
                st.write("Regressor type:", type(model.named_steps['regressor']).__name__)
        return model
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        st.error("Full error traceback:")
        st.code(traceback.format_exc())
        return None

def plot_signal(signal, title="PPG Signal"):
    try:
        # Ensure signal is a numpy array and has the correct shape
        signal = np.array(signal).flatten()
        
        # Create time axis based on signal length
        time = np.arange(len(signal)) / 1000  # Assuming 1000 Hz sampling rate
        
        # Create the plot
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(time, signal)
        ax.set_title(title)
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Amplitude (mV)")
        ax.grid(True)
        
        # Add some statistics to the plot
        stats_text = f"Mean: {np.mean(signal):.2f} mV\nStd: {np.std(signal):.2f} mV"
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        return fig
    except Exception as e:
        st.error(f"Error plotting signal: {str(e)}")
        st.error("Full error traceback:")
        st.code(traceback.format_exc())
        return None

def plot_signal_analysis(signal, fs=1000):
    """Create comprehensive signal analysis plots"""
    try:
        # Create a figure with subplots
        fig = plt.figure(figsize=(15, 10))
        
        # 1. Time Domain Plot
        ax1 = plt.subplot(2, 2, 1)
        time = np.arange(len(signal)) / fs
        ax1.plot(time, signal)
        ax1.set_title('Time Domain Signal')
        ax1.set_xlabel('Time (seconds)')
        ax1.set_ylabel('Amplitude')
        ax1.grid(True)
        
        # 2. Power Spectral Density
        ax2 = plt.subplot(2, 2, 2)
        freqs, psd = welch(signal, fs=fs, nperseg=1024)
        ax2.semilogy(freqs, psd)
        ax2.set_title('Power Spectral Density')
        ax2.set_xlabel('Frequency (Hz)')
        ax2.set_ylabel('Power/Frequency (dB/Hz)')
        ax2.grid(True)
        ax2.set_xlim(0, 10)  # Focus on 0-10 Hz range
        
        # 3. Histogram
        ax3 = plt.subplot(2, 2, 3)
        ax3.hist(signal, bins=50, density=True)
        ax3.set_title('Signal Distribution')
        ax3.set_xlabel('Amplitude')
        ax3.set_ylabel('Density')
        ax3.grid(True)
        
        # Add normal distribution curve
        mu, std = np.mean(signal), np.std(signal)
        x = np.linspace(mu - 3*std, mu + 3*std, 100)
        p = np.exp(-(x - mu)**2 / (2 * std**2)) / (std * np.sqrt(2 * np.pi))
        ax3.plot(x, p, 'r-', lw=2)
        
        # 4. Autocorrelation
        ax4 = plt.subplot(2, 2, 4)
        autocorr = np.correlate(signal, signal, mode='full')
        autocorr = autocorr[len(autocorr)//2:]
        ax4.plot(time[:len(autocorr)], autocorr)
        ax4.set_title('Autocorrelation')
        ax4.set_xlabel('Lag (seconds)')
        ax4.set_ylabel('Correlation')
        ax4.grid(True)
        
        plt.tight_layout()
        return fig
    except Exception as e:
        st.error(f"Error creating signal analysis plots: {str(e)}")
        st.error("Full error traceback:")
        st.code(traceback.format_exc())
        return None

def plot_peak_analysis(signal, fs=1000):
    """Create peak analysis plots"""
    try:
        # Find peaks
        peaks, properties = find_peaks(signal, height=0, distance=500)
        peak_heights = properties['peak_heights'] if 'peak_heights' in properties else signal[peaks]
        
        # Create figure
        fig = plt.figure(figsize=(15, 10))
        
        # 1. Signal with peaks
        ax1 = plt.subplot(2, 2, 1)
        time = np.arange(len(signal)) / fs
        ax1.plot(time, signal)
        ax1.plot(time[peaks], signal[peaks], 'ro')
        ax1.set_title('Signal with Detected Peaks')
        ax1.set_xlabel('Time (seconds)')
        ax1.set_ylabel('Amplitude')
        ax1.grid(True)
        
        # 2. Peak height distribution
        ax2 = plt.subplot(2, 2, 2)
        ax2.hist(peak_heights, bins=30)
        ax2.set_title('Peak Height Distribution')
        ax2.set_xlabel('Peak Height')
        ax2.set_ylabel('Count')
        ax2.grid(True)
        
        # 3. Inter-peak intervals
        intervals = np.diff(peaks) / fs
        ax3 = plt.subplot(2, 2, 3)
        ax3.hist(intervals, bins=30)
        ax3.set_title('Inter-Peak Interval Distribution')
        ax3.set_xlabel('Interval (seconds)')
        ax3.set_ylabel('Count')
        ax3.grid(True)
        
        # 4. Heart rate over time
        hr = 60 / intervals  # Convert to BPM
        ax4 = plt.subplot(2, 2, 4)
        ax4.plot(time[peaks[1:]], hr)
        ax4.set_title('Heart Rate Over Time')
        ax4.set_xlabel('Time (seconds)')
        ax4.set_ylabel('Heart Rate (BPM)')
        ax4.grid(True)
        
        plt.tight_layout()
        return fig
    except Exception as e:
        st.error(f"Error creating peak analysis plots: {str(e)}")
        st.error("Full error traceback:")
        st.code(traceback.format_exc())
        return None

def process_uploaded_file(uploaded_file):
    try:
        st.write(f"Processing file: {uploaded_file.name}")
        
        # Convert filename to lowercase for extension check
        file_extension = uploaded_file.name.lower().split('.')[-1]
        
        if file_extension in ['csv', 'txt', 'gtl']:
            # Try different encodings
            encodings = ['utf-8', 'latin1', 'cp1252', 'iso-8859-1']
            content = None
            
            for encoding in encodings:
                try:
                    content = uploaded_file.getvalue().decode(encoding)
                    st.write(f"Successfully decoded file using {encoding} encoding")
                    break
                except UnicodeDecodeError:
                    uploaded_file.seek(0)  # Reset file pointer
                    continue
            
            if content is None:
                # If all encodings fail, try reading as binary
                uploaded_file.seek(0)
                binary_data = uploaded_file.getvalue()
                # Convert binary data to string, replacing invalid characters
                content = ''.join(chr(b) if b < 128 else ' ' for b in binary_data)
                st.write("Using binary fallback reading method")
            
            lines = content.split('\n')
            st.write(f"Total number of lines in file: {len(lines)}")
            
            # Skip header lines until we find the data
            data_start = 0
            for i, line in enumerate(lines):
                if line.strip() and not any(x in line.lower() for x in ['msec', 'channels', 'analog', 'mv', 'sec', 'ch']):
                    data_start = i
                    st.write(f"Found data starting at line {i+1}")
                    st.write(f"First data line: {line.strip()}")
                    break
            
            # Extract data
            data = []
            for line in lines[data_start:]:
                if line.strip():
                    try:
                        # Split by comma and take the second value (CH1)
                        values = line.strip().split(',')
                        if len(values) >= 2:  # Make sure we have at least 2 columns
                            value = float(values[1])  # Take the second column (CH1)
                            data.append(value)
                    except (ValueError, IndexError) as e:
                        st.write(f"Skipping invalid line: {line.strip()} (Error: {str(e)})")
                        continue
            
            signal = np.array(data)
            
            if len(signal) == 0:
                st.error("No valid numeric data found in the file.")
                st.write("Debug information:")
                st.write(f"First 5 lines of file:")
                for i, line in enumerate(lines[:5]):
                    st.write(f"Line {i+1}: {line.strip()}")
                return None
            
            # Signal preprocessing
            # Remove DC offset
            signal = signal - np.mean(signal)
            
            # Apply bandpass filter (0.5-8 Hz for PPG)
            fs = 1000  # Sampling frequency
            nyquist = fs / 2
            low = 0.5 / nyquist
            high = 8.0 / nyquist
            b, a = butter(3, [low, high], btype='band')
            signal = filtfilt(b, a, signal)
            
            # Normalize amplitude
            signal = signal / np.std(signal)
            
            st.write(f"Signal length: {len(signal)}")
            st.write(f"Signal range: {np.min(signal):.2f} to {np.max(signal):.2f}")
            st.write(f"Signal mean: {np.mean(signal):.2f}")
            st.write(f"Signal std: {np.std(signal):.2f}")
                
        elif file_extension == 'mat':
            mat_data = scipy.io.loadmat(uploaded_file)
            
            # Check available keys in the .mat file
            available_keys = [key for key in mat_data.keys() if not key.startswith('__')]
            st.write(f"Available data keys in .mat file: {available_keys}")
            
            # Try to find the signal data
            if 'signal' in mat_data:
                signal = mat_data['signal'].flatten()
            elif 'data' in mat_data:
                signal = mat_data['data'].flatten()
            elif 'ppg' in mat_data:
                signal = mat_data['ppg'].flatten()
            elif len(available_keys) > 0:
                # Use the first available key that contains numeric data
                for key in available_keys:
                    data = mat_data[key]
                    if isinstance(data, np.ndarray) and data.size > 0:
                        signal = data.flatten()
                        st.write(f"Using data from key: {key}")
                        break
            else:
                st.error("Could not find signal data in the .mat file. Please ensure the file contains PPG signal data.")
                return None
            
            # Signal preprocessing
            # Remove DC offset
            signal = signal - np.mean(signal)
            
            # Apply bandpass filter (0.5-8 Hz for PPG)
            fs = 1000  # Sampling frequency
            nyquist = fs / 2
            low = 0.5 / nyquist
            high = 8.0 / nyquist
            b, a = butter(3, [low, high], btype='band')
            signal = filtfilt(b, a, signal)
            
            # Normalize amplitude
            signal = signal / np.std(signal)
                
            st.write(f"Successfully read MAT file. Signal length: {len(signal)}")
        else:
            st.error(f"Unsupported file format: {file_extension}. Please upload a .csv, .mat, .txt, or .gtl file.")
            return None
        
        # Basic signal validation
        if len(signal) < 1000:  # Minimum signal length check
            st.error("Signal is too short. Please upload a longer signal.")
            return None
            
        if np.all(signal == 0):  # Check if signal is all zeros
            st.error("Invalid signal: all values are zero.")
            return None
            
        return signal
    except Exception as e:
        st.error(f"Error processing file: {str(e)}")
        st.error("Full error traceback:")
        st.code(traceback.format_exc())
        return None

# Main app
def main():
    st.title("🫀 PPG Glucose Predictor")
    st.write("Upload a PPG signal file to predict glucose levels")

    # Sidebar for user inputs
    st.sidebar.header("User Information")
    age = st.sidebar.number_input("Age", min_value=1, max_value=120, value=25)
    gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
    height = st.sidebar.number_input("Height (cm)", min_value=100, max_value=250, value=170)
    weight = st.sidebar.number_input("Weight (kg)", min_value=20, max_value=200, value=65)

    # File upload - updated to include .gtl and .txt files
    uploaded_file = st.file_uploader("Upload PPG Signal File", type=['csv', 'mat', 'txt', 'gtl'])

    if uploaded_file is not None:
        # Process the uploaded file
        signal = process_uploaded_file(uploaded_file)
        
        if signal is not None:
            try:
                # Display signal analysis plots
                st.subheader("Signal Analysis")
                fig_analysis = plot_signal_analysis(signal)
                if fig_analysis is not None:
                    st.pyplot(fig_analysis)
                
                # Display peak analysis plots
                st.subheader("Peak Analysis")
                fig_peaks = plot_peak_analysis(signal)
                if fig_peaks is not None:
                    st.pyplot(fig_peaks)

                # Extract features
                st.write("Extracting features...")
                features = extract_features(signal, age=age, gender=gender, height=height, weight=weight)
                st.write("Features extracted successfully!")
                
                # Debug feature information
                st.write("Feature names:", list(features.columns))
                st.write("Feature values before scaling:")
                st.write(features)
                
                # Load model and make prediction
                model = load_model()
                if model is not None:
                    # Make prediction
                    st.write("Making prediction...")
                    prediction = model.predict(features)[0]
                    st.write("Raw prediction value:", prediction)
                    
                    # Display prediction
                    st.subheader("Prediction Results")
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Predicted Glucose Level", f"{prediction:.1f} mg/dL")
                    with col2:
                        # Add a gauge chart for visualization
                        fig, ax = plt.subplots(figsize=(6, 2))
                        ax.barh(0, prediction, color='green' if 70 <= prediction <= 180 else 'red')
                        ax.set_xlim(0, 300)
                        ax.set_yticks([])
                        ax.set_xlabel("Glucose Level (mg/dL)")
                        st.pyplot(fig)

                    # Display feature importance
                    st.subheader("Feature Importance")
                    if hasattr(model, 'named_steps') and hasattr(model.named_steps['regressor'], 'feature_importances_'):
                        importance = pd.DataFrame({
                            'Feature': features.columns,
                            'Importance': model.named_steps['regressor'].feature_importances_
                        }).sort_values('Importance', ascending=False)
                        
                        fig, ax = plt.subplots(figsize=(10, 6))
                        ax.barh(importance['Feature'], importance['Importance'])
                        ax.set_title("Feature Importance")
                        st.pyplot(fig)
                        
                        # Display top 5 most important features
                        st.write("Top 5 most important features:")
                        st.write(importance.head())
            except Exception as e:
                st.error(f"Error during processing: {str(e)}")
                st.error("Full error traceback:")
                st.code(traceback.format_exc())

    # Add information about normal glucose ranges
    st.sidebar.header("Normal Glucose Ranges")
    st.sidebar.info("""
    - Fasting: 70-100 mg/dL
    - After meals: < 180 mg/dL
    - Random: 70-140 mg/dL
    """)

if __name__ == "__main__":
    main()

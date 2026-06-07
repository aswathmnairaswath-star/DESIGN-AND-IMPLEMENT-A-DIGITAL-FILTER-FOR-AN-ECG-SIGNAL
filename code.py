import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

# --- 1. Generate a simulated noisy ECG signal ---
fs = 500  # Sampling frequency in Hz
t = np.arange(0, 2, 1/fs)
# Simulated clean signal (simple sine waves for demonstration) + 50Hz Noise
clean_ecg = np.sin(2 * np.pi * 1.5 * t) + 0.5 * np.sin(2 * np.pi * 5 * t) 
noise_50hz = 0.5 * np.sin(2 * np.pi * 50 * t)
noisy_ecg = clean_ecg + noise_50hz

# --- 2. IIR Filter Design (Notch) ---
f0 = 50.0  # Frequency to be removed
Q = 30.0   # Quality factor
b_iir, a_iir = signal.iirnotch(f0, Q, fs)
filtered_ecg_iir = signal.filtfilt(b_iir, a_iir, noisy_ecg)

# --- 3. FIR Filter Design (Bandstop/Notch equivalent) ---
numtaps = 101  # Order of the FIR filter (must be odd)
edges = [0, 48, 52, 0.5*fs] # Define the stopband
fir_coeffs = signal.remez(numtaps, edges, [1, 0], fs=fs)
filtered_ecg_fir = signal.filtfilt(fir_coeffs, 1.0, noisy_ecg)

# --- 4. Plotting (Time Domain) ---
plt.figure(figsize=(12, 6))
plt.plot(t, noisy_ecg, label='Noisy Signal', alpha=0.5)
plt.plot(t, filtered_ecg_iir, label='IIR Filtered (Notch)', linewidth=2)
plt.plot(t, filtered_ecg_fir, label='FIR Filtered', linestyle='dashed', linewidth=2)
plt.title("ECG Signal Filtering")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.legend()
plt.show()

# (You will also need to use signal.freqz to plot the frequency response)


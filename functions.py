import numpy as np
from scipy.io import wavfile
from scipy.signal import find_peaks
import matplotlib.pyplot as plt

# Audio Loading and Processing Functions
def load_audio(file_path):
    try:
        sample_rate, data = wavfile.read(file_path)
        # Convert to mono if stereo
        if len(data.shape) > 1:
            data = np.mean(data, axis=1)
        # Normalize data
        data = data.astype(np.float32)
        max_val = np.max(np.abs(data))
        if max_val > 0:  # Prevent division by zero
            data = data / max_val
        return sample_rate, data
    except Exception as e:
        raise Exception(f"Error loading audio file: {str(e)}")

def frame_audio(audio_data, sample_rate, frame_length_ms=20, overlap_percent=0):
    try:
        frame_length = int(sample_rate * frame_length_ms / 1000)
        
        # Calculate the frame step size based on overlap
        overlap_fraction = overlap_percent / 100.0
        frame_step = int(frame_length * (1 - overlap_fraction))
        
        # Ensure minimum step size of 1 sample
        frame_step = max(1, frame_step)
        
        # Calculate the total number of frames
        num_frames = int(1 + np.floor((len(audio_data) - frame_length) / frame_step))
        
        # Ensure we have at least one frame
        if num_frames <= 0:
            return np.array([audio_data]), frame_length, frame_length
        
        # Create an array to hold the frames
        frames = np.zeros((num_frames, frame_length))
        
        # Extract frames with overlap
        for i in range(num_frames):
            start = i * frame_step
            end = start + frame_length
            if end <= len(audio_data):  # Ensure we don't go out of bounds
                frames[i] = audio_data[start:end]
        
        return frames, frame_length, frame_step
    except Exception as e:
        raise Exception(f"Error framing audio: {str(e)}")

# Frame-Level Features
def calculate_volume(frames):
    return np.sqrt(np.mean(frames**2, axis=1))

def calculate_ste(frames):
    return np.mean(frames**2, axis=1)

def calculate_zcr(frames, frame_length):
    # Use numpy vectorization for better performance
    # Count sign changes and normalize
    sign_changes = np.sum(np.diff(np.signbit(frames), axis=1), axis=1)
    return sign_changes / (2 * frame_length)

def calculate_sr(volume, zcr, vol_threshold=0.01, zcr_threshold=0.05):
    # If volume and ZCR below thresholds, frame is silent
    return np.where((volume < vol_threshold) & (zcr < zcr_threshold), 1, 0)

def calculate_autocorrelation(frames, max_lag=None):
    num_frames, frame_length = frames.shape
    
    if max_lag is None:
        max_lag = frame_length
    else:
        max_lag = min(max_lag, frame_length)
    
    # Initialize autocorrelation array
    autocorr = np.zeros((num_frames, max_lag))
    
    for n, frame in enumerate(frames):
        for l in range(max_lag):
            # Direct implementation of the formula Rn(l) = Σ(i=0 to N-l-1) sn(i) * sn(i+l)
            autocorr[n, l] = np.sum(frame[:frame_length-l] * frame[l:])
    
    # Normalize by the zero-lag autocorrelation (energy)
    for n in range(num_frames):
        if autocorr[n, 0] > 0:  # Prevent division by zero
            autocorr[n] = autocorr[n] / autocorr[n, 0]
    
    return autocorr

def calculate_amdf(frames, max_lag=None):
    num_frames, frame_length = frames.shape
    
    if max_lag is None:
        max_lag = frame_length
    else:
        max_lag = min(max_lag, frame_length)
    
    # Initialize AMDF array
    amdf = np.zeros((num_frames, max_lag))
    
    for n, frame in enumerate(frames):
        for l in range(max_lag):
            # Direct implementation of the formula An(l) = Σ(i=0 to N-l-1) |sn(i+l) - sn(i)|
            amdf[n, l] = np.sum(np.abs(frame[l:] - frame[:frame_length-l]))
    
    # Normalize by the maximum value in each frame
    for n in range(num_frames):
        max_val = np.max(amdf[n])
        if max_val > 0:  # Prevent division by zero
            amdf[n] = amdf[n] / max_val
    
    return amdf

def estimate_f0(autocorr_or_amdf, sample_rate, frame_length, min_freq=50, max_freq=500, method="autocorr", voiced_unvoiced=None):

    num_frames = autocorr_or_amdf.shape[0]
    f0 = np.zeros(num_frames)
    
    # Convert frequency limits to lag samples
    min_lag = max(int(sample_rate / max_freq), 1) if max_freq > 0 else 1
    max_lag = min(int(sample_rate / min_freq), frame_length - 1) if min_freq > 0 else frame_length - 1
    
    for i in range(num_frames):
        # Skip non-voiced frames if voiced_unvoiced is provided
        if voiced_unvoiced is not None and voiced_unvoiced[i] != 1:
            continue
            
        if method == "autocorr":
            # For autocorrelation, look for the highest peak after the first minimum
            # Skip the first few lags to avoid detecting the peak at lag 0
            data = autocorr_or_amdf[i, min_lag:max_lag]
            
            # Find first minimum
            first_min_idx = 0
            for j in range(1, len(data)-1):
                if data[j] < data[j-1] and data[j] <= data[j+1]:
                    first_min_idx = j
                    break
            
            # Find maximum after first minimum
            if first_min_idx < len(data) - 1:
                search_range = data[first_min_idx:]
                if len(search_range) > 0:
                    max_idx = np.argmax(search_range) + first_min_idx
                    peak_lag = max_idx + min_lag
                    f0[i] = sample_rate / peak_lag
        
        else:  # AMDF
            # For AMDF, find the first strong minimum
            # First invert so we can look for peaks
            data = 1 - autocorr_or_amdf[i, min_lag:max_lag]
            
            # Find all peaks (maxima in inverted AMDF are minima in original)
            peaks = []
            for j in range(1, len(data)-1):
                if data[j] > data[j-1] and data[j] >= data[j+1]:
                    peaks.append((j, data[j]))
            
            if peaks:
                # Sort peaks by height (largest first)
                peaks.sort(key=lambda x: x[1], reverse=True)
                # Take the highest peak (deepest valley in original AMDF)
                peak_idx = peaks[0][0]
                peak_lag = peak_idx + min_lag
                f0[i] = sample_rate / peak_lag
    
    # Apply reasonable limits to F0 values
    f0 = np.where((f0 < min_freq) | (f0 > max_freq), 0, f0)
    
    return f0

def detect_voiced_unvoiced(volume, zcr, f0=None, vol_threshold=0.05, zcr_threshold=0.1, ste_threshold=0.03):
    # Ensure all input arrays have the same length
    min_length = min(len(volume), len(zcr))
    volume = volume[:min_length]
    zcr = zcr[:min_length]
    
    # Initialize result array
    result = np.zeros(min_length)
    
    # Calculate short time energy
    ste = volume ** 2
    
    # First detect silence based on volume threshold
    silence_mask = (volume < vol_threshold)
    result[silence_mask] = 0
    
    # Among non-silent frames
    non_silence = ~silence_mask
    
    # Unvoiced frames criteria (linguistically accurate):
    # 1. Not silent
    # 2. High ZCR (unvoiced sounds like fricatives have higher ZCR)
    # 3. Low energy (unvoiced sounds have lower energy)
    unvoiced = non_silence & (zcr >= zcr_threshold) & (ste < ste_threshold)
    result[unvoiced] = 2
    
    # Voiced frames are the remaining non-silent frames that are not unvoiced
    voiced = non_silence & ~unvoiced
    result[voiced] = 1
    
    return result

# Clip-Level Features
def calculate_vstd(volume):
    max_vol = np.max(volume)
    if max_vol > 0:  # Prevent division by zero
        return np.std(volume) / max_vol
    return 0

def calculate_vdr(volume):
    min_vol = np.min(volume)
    max_vol = np.max(volume)
    if max_vol > 0:  # Prevent division by zero
        return (max_vol - min_vol) / max_vol
    return 0

def calculate_vu(volume):
    # Find local maxima and minima
    peaks, _ = find_peaks(volume)
    valleys, _ = find_peaks(-volume)
    
    # Return 0 if no peaks or valleys found
    if len(peaks) == 0 or len(valleys) == 0:
        return 0
    
    # Sum the differences between adjacent peaks and valleys
    vu = 0
    for i in range(min(len(peaks), len(valleys))):
        p_idx = peaks[i]
        v_idx = valleys[i]
        vu += abs(volume[p_idx] - volume[v_idx])  # Use abs to ensure positive value
    
    return vu

def short_time_energy(y, sr, frame_length=1, plot=False):
    # Calculate the number of samples per frame
    samples_per_frame = int(sr * frame_length)
    
    # Calculate the number of frames
    num_frames = int(len(y) / samples_per_frame)
    
    # Initialize energy array
    energies = np.zeros(num_frames)
    
    # Calculate energy for each frame
    for i in range(num_frames):
        start = i * samples_per_frame
        end = start + samples_per_frame
        if end <= len(y):
            frame = y[start:end]
            energies[i] = np.sum(frame**2) / len(frame)
    
    # Optional plot
    if plot:
        plt.figure(figsize=(10, 4))
        plt.plot(np.arange(num_frames) * frame_length, energies)
        plt.xlabel('Time (s)')
        plt.ylabel('Energy')
        plt.title('Short-Time Energy')
        plt.grid(True)
        plt.show()
    
    return energies

def calculate_lster(ste, frame_length, sample_rate, frame_step=None):
    
    if len(ste) == 0:
        return 0
    
    # If frame_step is not provided, assume non-overlapping frames
    if frame_step is None:
        frame_step = frame_length
    
    # Calculate number of frames in a 1-second window
    frames_per_second = int(sample_rate / frame_step)
    
    # If we have fewer frames than frames_per_second, use all available frames
    if len(ste) <= frames_per_second:
        return calculate_lster_single_window(ste)
    
    # Divide STE into 1-second windows
    num_windows = len(ste) // frames_per_second
    lster_values = []
    
    for i in range(num_windows):
        start_idx = i * frames_per_second
        end_idx = start_idx + frames_per_second
        window_ste = ste[start_idx:end_idx]
        
        # Calculate LSTER for this window
        window_lster = calculate_lster_single_window(window_ste)
        lster_values.append(window_lster)
    
    # Handle remaining frames if any
    if len(ste) % frames_per_second > frames_per_second // 2:
        # If we have at least half a second worth of remaining frames
        remaining_frames = ste[num_windows * frames_per_second:]
        window_lster = calculate_lster_single_window(remaining_frames)
        lster_values.append(window_lster)
    
    # Return average LSTER across all windows
    return np.mean(lster_values) if lster_values else 0

def calculate_lster_single_window(ste):

    if len(ste) == 0:
        return 0
    
    # Normalize STE values to [0,1] range
    max_ste = np.max(ste)
    if max_ste > 0:
        ste_norm = ste / max_ste
    else:
        return 0.5  # Default value when all STEs are zero
    
    # Calculate reference STE using mean as requested
    ref_ste = np.mean(ste_norm)
    
    # Use a threshold of 0.5 * ref_ste as in the original implementation
    # This is the standard threshold used in LSTER calculations
    threshold = 0.5 * ref_ste
    
    # Vectorized calculation instead of loop for better performance
    sign_terms = np.sign(threshold - ste_norm) + 1
    sum_value = np.sum(sign_terms)
    
    # Calculate LSTER
    lster = sum_value / (2 * len(ste_norm))
    
    return lster

def calculate_zstd(zcr):
    return np.std(zcr)

def calculate_hzcrr(zcr):
    if len(zcr) == 0:
        return 0
        
    # Using a window of approximately 1 second
    window_size = min(25, max(1, len(zcr) // 4))
    num_frames = len(zcr)
    hzcrr = 0
    
    for i in range(0, num_frames, window_size):
        end = min(i + window_size, num_frames)
        window = zcr[i:end]
        if len(window) == 0:
            continue
            
        avg_zcr = np.mean(window)
        if avg_zcr > 0:  # Prevent issues with zero average
            # Count frames with ZCR > 1.5 * avg_ZCR
            high_zcr_count = np.sum(window > 1.5 * avg_zcr)
            hzcrr += high_zcr_count
    
    # Normalize by total number of frames
    return hzcrr / num_frames

# Classification Functions
def detect_silence(sr_frames, frame_length, sample_rate, min_consecutive=1, frame_step=None):
    if len(sr_frames) == 0:
        return []
        
    # If frame_step is not provided, assume non-overlapping frames
    if frame_step is None:
        frame_step = frame_length
        
    silence_regions = []
    current_region = None
    
    for i, is_silent in enumerate(sr_frames):
        if is_silent == 1:  # Frame is silent
            if current_region is None:
                current_region = [i, i]
            else:
                current_region[1] = i
        else:  # Frame is not silent
            if current_region is not None:
                if current_region[1] - current_region[0] + 1 >= min_consecutive:
                    # Convert frame indices to time based on frame_step
                    start_time = current_region[0] * frame_step / sample_rate
                    # End time includes the full frame, not just the step
                    end_time = (current_region[1] * frame_step + frame_length) / sample_rate
                    silence_regions.append([start_time, end_time])
                current_region = None
    
    # Add last region if file ends with silence
    if current_region is not None:
        if current_region[1] - current_region[0] + 1 >= min_consecutive:
            start_time = current_region[0] * frame_step / sample_rate
            end_time = (current_region[1] * frame_step + frame_length) / sample_rate
            silence_regions.append([start_time, end_time])
    
    return silence_regions

# Visualization Functions
def plot_waveform(audio_data, sample_rate, silence_regions=None, voiced_unvoiced=None, frame_length=None, frame_step=None):
    fig, ax = plt.subplots(figsize=(10, 4))
    time = np.arange(len(audio_data)) / sample_rate
    ax.plot(time, audio_data, color='b', alpha=0.7)
    
    # Highlight silence regions
    if silence_regions is not None and len(silence_regions) > 0:
        for region in silence_regions:
            ax.axvspan(region[0], region[1], color='r', alpha=0.2)
    
    # Highlight voiced/unvoiced regions
    if voiced_unvoiced is not None and frame_length is not None:
        # If frame_step is not provided, assume non-overlapping frames
        if frame_step is None:
            frame_step = frame_length
            
        # Calculate frame times based on frame_step
        frame_time = np.arange(len(voiced_unvoiced)) * frame_step / sample_rate
        frame_end_time = frame_time + (frame_length / sample_rate)
        
        for i in range(len(voiced_unvoiced)):
            start_time = frame_time[i]
            end_time = frame_end_time[i]
            
            # Ensure end_time doesn't exceed audio length
            if end_time > time[-1]:
                end_time = time[-1]
                
            if voiced_unvoiced[i] == 1:  # Voiced
                ax.axvspan(start_time, end_time, color='g', alpha=0.2)
            elif voiced_unvoiced[i] == 2:  # Unvoiced
                ax.axvspan(start_time, end_time, color='y', alpha=0.2)
    
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Amplitude')
    ax.set_title('Audio Waveform')
    ax.grid(True)
    
    # Add a legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='r', alpha=0.2, label='Silence'),
        Patch(facecolor='g', alpha=0.2, label='Voiced'),
        Patch(facecolor='y', alpha=0.2, label='Unvoiced')
    ]
    ax.legend(handles=legend_elements, loc='upper right')
    
    return fig

def plot_frame_features(time, volume, ste, zcr, f0=None):
    num_plots = 3 if f0 is None else 4
    fig, axs = plt.subplots(num_plots, 1, figsize=(10, 2.5 * num_plots), sharex=True)
    
    # Ensure all arrays have the same length by truncating to the shortest length
    min_length = min(len(time), len(volume), len(ste), len(zcr))
    
    if f0 is not None:
        min_length = min(min_length, len(f0))
    
    # Use only up to min_length elements
    t = time[:min_length]
    vol = volume[:min_length]
    ste_vals = ste[:min_length]
    zcr_vals = zcr[:min_length]
    
    # Volume
    axs[0].plot(t, vol)
    axs[0].set_ylabel('Volume')
    axs[0].grid(True)
    
    # STE
    axs[1].plot(t, ste_vals)
    axs[1].set_ylabel('STE')
    axs[1].grid(True)
    
    # ZCR
    axs[2].plot(t, zcr_vals)
    axs[2].set_ylabel('ZCR')
    axs[2].grid(True)
    
    # F0 (if provided)
    if f0 is not None:
        f0_vals = f0[:min_length]
        axs[3].plot(t, f0_vals)
        axs[3].set_ylabel('F0 (Hz)')
        axs[3].grid(True)
    
    plt.xlabel('Time (s)')
    plt.tight_layout()
    
    return fig

def plot_clip_features(features_dict):
    features = list(features_dict.keys())
    values = list(features_dict.values())
    
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(features, values)
    
    # Add value labels on top of bars
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.3f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom', rotation=0)
    
    ax.set_ylabel('Value')
    ax.set_title('Clip-Level Features')
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    return fig

def classify_speech_music_multi(features_dict):
    
    # Feature thresholds based on literature and empirical observations
    thresholds = {
        'LSTER': {'speech': 0.25, 'music': 0.15, 'weight': 0.35},  # Higher in speech
        'ZSTD': {'speech': 0.025, 'music': 0.015, 'weight': 0.3},  # Higher in speech
        'HZCRR': {'speech': 0.1, 'music': 0.05, 'weight': 0.2},    # Higher in speech
        'VDR': {'speech': 0.7, 'music': 0.5, 'weight': 0.15}       # Higher in speech
    }
    
    # Calculate individual feature scores (0 = music, 1 = speech)
    feature_scores = {}
    
    # LSTER: Higher values indicate speech
    if 'LSTER' in features_dict:
        lster = features_dict['LSTER']
        if lster <= thresholds['LSTER']['music']:
            feature_scores['LSTER'] = 0  # Strong music indication
        elif lster >= thresholds['LSTER']['speech']:
            feature_scores['LSTER'] = 1  # Strong speech indication
        else:
            # Linear interpolation between thresholds
            range_size = thresholds['LSTER']['speech'] - thresholds['LSTER']['music']
            relative_pos = (lster - thresholds['LSTER']['music']) / range_size
            feature_scores['LSTER'] = relative_pos
    else:
        feature_scores['LSTER'] = 0.5  # Neutral if missing
    
    # ZSTD: Higher values indicate speech
    if 'ZSTD' in features_dict:
        zstd = features_dict['ZSTD']
        if zstd <= thresholds['ZSTD']['music']:
            feature_scores['ZSTD'] = 0  # Strong music indication
        elif zstd >= thresholds['ZSTD']['speech']:
            feature_scores['ZSTD'] = 1  # Strong speech indication
        else:
            # Linear interpolation between thresholds
            range_size = thresholds['ZSTD']['speech'] - thresholds['ZSTD']['music']
            relative_pos = (zstd - thresholds['ZSTD']['music']) / range_size
            feature_scores['ZSTD'] = relative_pos
    else:
        feature_scores['ZSTD'] = 0.5  # Neutral if missing
    
    # HZCRR: Higher values indicate speech
    if 'HZCRR' in features_dict:
        hzcrr = features_dict['HZCRR']
        if hzcrr <= thresholds['HZCRR']['music']:
            feature_scores['HZCRR'] = 0  # Strong music indication
        elif hzcrr >= thresholds['HZCRR']['speech']:
            feature_scores['HZCRR'] = 1  # Strong speech indication
        else:
            # Linear interpolation between thresholds
            range_size = thresholds['HZCRR']['speech'] - thresholds['HZCRR']['music']
            relative_pos = (hzcrr - thresholds['HZCRR']['music']) / range_size
            feature_scores['HZCRR'] = relative_pos
    else:
        feature_scores['HZCRR'] = 0.5  # Neutral if missing
    
    # VDR: Higher values indicate speech
    if 'VDR' in features_dict:
        vdr = features_dict['VDR']
        if vdr <= thresholds['VDR']['music']:
            feature_scores['VDR'] = 0  # Strong music indication
        elif vdr >= thresholds['VDR']['speech']:
            feature_scores['VDR'] = 1  # Strong speech indication
        else:
            # Linear interpolation between thresholds
            range_size = thresholds['VDR']['speech'] - thresholds['VDR']['music']
            relative_pos = (vdr - thresholds['VDR']['music']) / range_size
            feature_scores['VDR'] = relative_pos
    else:
        feature_scores['VDR'] = 0.5  # Neutral if missing
    
    # Calculate weighted combined score
    combined_score = 0
    total_weight = 0
    
    for feature, score in feature_scores.items():
        if feature in thresholds:
            weight = thresholds[feature]['weight']
            combined_score += score * weight
            total_weight += weight
    
    # Normalize combined score if we have valid weights
    if total_weight > 0:
        combined_score /= total_weight
    
    # Determine classification based on combined score
    if combined_score >= 0.7:
        classification = "Speech"
    elif combined_score <= 0.3:
        classification = "Music"
    else:
        classification = "Mixed"
    
    # Calculate confidence (how far from the decision boundary)
    if combined_score >= 0.5:
        confidence = (combined_score - 0.5) * 2  # Scale 0.5-1.0 to 0-1
    else:
        confidence = (0.5 - combined_score) * 2  # Scale 0.0-0.5 to 1-0
    
    return classification, combined_score, confidence, feature_scores

def visualize_classification_result(features_dict):
    # Get classification results
    classification, score, confidence, feature_scores = classify_speech_music_multi(features_dict)
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), gridspec_kw={'height_ratios': [1, 2]})
    
    # Plot 1: Overall classification score
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.axvspan(0, 0.3, alpha=0.3, color='blue', label='Music')
    ax1.axvspan(0.3, 0.7, alpha=0.3, color='purple', label='Mixed')
    ax1.axvspan(0.7, 1, alpha=0.3, color='red', label='Speech')
    
    # Add markers for the labels
    ax1.text(0.15, 0.5, 'Music', ha='center', va='center', fontsize=12)
    ax1.text(0.5, 0.5, 'Mixed', ha='center', va='center', fontsize=12)
    ax1.text(0.85, 0.5, 'Speech', ha='center', va='center', fontsize=12)
    
    # Add the score marker
    ax1.scatter(score, 0.5, color='black', s=150, zorder=5, marker='X')
    ax1.annotate(f'Score: {score:.2f}\nConfidence: {confidence:.2f}', 
                 xy=(score, 0.5), xytext=(score, 0.8),
                 arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=.2"))
    
    # Set titles and remove y-axis
    ax1.set_title(f'Classification: {classification}', fontsize=14)
    ax1.set_yticks([])
    ax1.set_xlabel('Score (0 = Music, 1 = Speech)')
    ax1.grid(axis='x')
    
    # Plot 2: Feature breakdown
    # Sort features by their weight
    weights = {
        'LSTER': 0.35,
        'ZSTD': 0.3,
        'HZCRR': 0.2,
        'VDR': 0.15
    }
    
    feature_names = list(feature_scores.keys())
    feature_names.sort(key=lambda x: weights.get(x, 0), reverse=True)
    
    feature_values = [feature_scores[f] for f in feature_names]
    
    # Create horizontal bar chart
    bars = ax2.barh(feature_names, feature_values, height=0.6)
    
    # Add feature weights to the y-axis labels
    labels = [f"{f} (w={weights.get(f, 0):.2f})" for f in feature_names]
    ax2.set_yticks(range(len(feature_names)))
    ax2.set_yticklabels(labels)
    
    # Color bars based on their values (red for speech, blue for music)
    for i, bar in enumerate(bars):
        bar_value = feature_values[i]
        # Linear color gradient from blue (0) to red (1)
        bar.set_color(plt.cm.coolwarm(bar_value))
    
    # Add value labels to the bars
    for i, v in enumerate(feature_values):
        ax2.text(v + 0.02, i, f"{v:.2f}", va='center')
    
    # Set limits and labels
    ax2.set_xlim(0, 1.1)
    ax2.set_title('Feature Contribution (0 = Music, 1 = Speech)')
    ax2.grid(axis='x')
    
    plt.tight_layout()
    return fig

def integrate_classification_to_app(features_dict):

    classification, score, confidence, feature_scores = classify_speech_music_multi(features_dict)
    
    # Create results dictionary
    results = {
        'classification': classification,
        'score': score,
        'confidence': confidence,
        'feature_scores': feature_scores,
        
        # Add analysis text based on the results
        'analysis': {
            'description': f"The audio was classified as {classification} with {confidence:.2f} confidence.",
            'feature_analysis': []
        }
    }
    
    # Add feature-specific analysis
    for feature, value in feature_scores.items():
        if feature == 'LSTER':
            if value > 0.7:
                analysis = f"LSTER: {features_dict['LSTER']:.3f} - High value indicates significant energy variations typical of speech."
            elif value < 0.3:
                analysis = f"LSTER: {features_dict['LSTER']:.3f} - Low value indicates consistent energy distribution typical of music."
            else:
                analysis = f"LSTER: {features_dict['LSTER']:.3f} - Moderate value shows mixed energy characteristics."
            
        elif feature == 'ZSTD':
            if value > 0.7:
                analysis = f"ZSTD: {features_dict['ZSTD']:.3f} - High zero-crossing variability indicates varied phonetic content in speech."
            elif value < 0.3:
                analysis = f"ZSTD: {features_dict['ZSTD']:.3f} - Low zero-crossing variability typical of music's tonal consistency."
            else:
                analysis = f"ZSTD: {features_dict['ZSTD']:.3f} - Moderate zero-crossing variability."
                
        elif feature == 'HZCRR':
            if value > 0.7:
                analysis = f"HZCRR: {features_dict['HZCRR']:.3f} - Many high zero-crossing frames suggest fricatives and unvoiced sounds in speech."
            elif value < 0.3:
                analysis = f"HZCRR: {features_dict['HZCRR']:.3f} - Few high zero-crossing frames typical of music's harmonic structure."
            else:
                analysis = f"HZCRR: {features_dict['HZCRR']:.3f} - Moderate presence of high zero-crossing frames."
                
        elif feature == 'VDR':
            if value > 0.7:
                analysis = f"VDR: {features_dict['VDR']:.3f} - Wide dynamic range typical of speech's natural volume variations."
            elif value < 0.3:
                analysis = f"VDR: {features_dict['VDR']:.3f} - Narrow dynamic range suggests controlled volume typical of music."
            else:
                analysis = f"VDR: {features_dict['VDR']:.3f} - Moderate dynamic range."
                
        results['analysis']['feature_analysis'].append(analysis)
    
    return results
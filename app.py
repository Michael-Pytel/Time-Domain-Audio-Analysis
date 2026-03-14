import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import tempfile
import os
import json
import pandas as pd
import csv
from functions import *

def main():
    st.set_page_config(page_title="Audio Analysis", layout="wide")
    
    st.title("Audio Signal Analysis")
    
    # File upload
    uploaded_file = st.file_uploader("Upload WAV File", type=["wav"])
    
    if uploaded_file is not None:
        # Create a temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_file_path = tmp_file.name
        
        try:
            # Load audio and display
            sample_rate, audio_data = load_audio(tmp_file_path)
            st.audio(uploaded_file, format='audio/wav')
            
            # Settings in sidebar
            st.sidebar.header("Analysis Settings")
            frame_length_ms = st.sidebar.slider("Frame Length (ms)", 10, 40, 20, key="frame_length_ms")
            overlap_percent = st.sidebar.slider("Frame Overlap (%)", 0, 75, 30, key="overlap_percent")
            
            st.sidebar.info("""
            **Frame Overlap:**
            - 0%: No overlap (frames are consecutive)
            - 30-50%: Recommended for better feature extraction
            - Higher values improve temporal resolution but increase computation time
            """)
            
            # Process audio into frames with overlap
            frames, frame_length, frame_step = frame_audio(audio_data, sample_rate, frame_length_ms, overlap_percent)
            
            # Create three tabs
            tab1, tab2, tab3 = st.tabs(["Frame Analysis", "Clip Analysis", "Statistics & Export"])
            
            # Tab 1: Frame Analysis
            with tab1:
                st.header("Frame-Level Analysis")
                
                # Sliders for silence thresholds
                col1, col2 = st.columns(2)
                with col1:
                    silence_threshold = st.slider("Volume threshold for silence", 0.0, 0.1, 0.02, 0.01, 
                                                key="silence_vol_threshold")
                with col2:
                    zcr_threshold = st.slider("ZCR threshold for silence", 0.0, 0.5, 0.08, 0.01, 
                                            key="silence_zcr_threshold")
                
                # Linguistic-based parameters for voiced/unvoiced detection
                st.subheader("Voiced/Unvoiced Detection Parameters")
                st.markdown("""
                **Linguistic principles applied:**
                - **Unvoiced sounds** (like s, f, t, k, p): Low energy (STE) + High zero-crossing rate (ZCR)
                - **Voiced sounds** (like vowels, m, n, l): Higher energy + Lower ZCR
                """)
                
                col1, col2 = st.columns(2)
                with col1:
                    voiced_zcr_threshold = st.slider("ZCR threshold", 0.05, 0.5, 0.09, 0.01, 
                                            key="voiced_zcr_threshold",
                                            help="Frames with ZCR above this threshold are classified as unvoiced (if they also have low energy)")
                with col2:
                    ste_threshold = st.slider("Energy threshold", 0.0, 0.2, 0.04, 0.01,
                                            key="ste_threshold",
                                            help="Frames with energy below this threshold are classified as unvoiced (if they also have high ZCR)")
                
                # Calculate basic features
                volume = calculate_volume(frames)
                ste = calculate_ste(frames)
                zcr = calculate_zcr(frames, frame_length)
                
                # Calculate autocorrelation and AMDF for F0 estimation
                max_lag = int(frame_length * 0.5)
                autocorr = calculate_autocorrelation(frames, max_lag)
                amdf = calculate_amdf(frames, max_lag)
                
                # Calculate silence regions
                sr = calculate_sr(volume, zcr, silence_threshold, zcr_threshold)
                silence_regions = detect_silence(sr, frame_length, sample_rate, min_consecutive=3, frame_step=frame_step)
                
                # Calculate Time axis for plots - correct for different lengths
                frame_time = np.arange(len(frames)) * frame_step / sample_rate
                
                # First ensure basic feature arrays have consistent lengths for voiced/unvoiced detection
                basic_min_length = min(len(volume), len(zcr), len(sr))
                
                # Use the improved voiced/unvoiced detection based on linguistic principles
                voiced_unvoiced = detect_voiced_unvoiced(
                    volume[:basic_min_length], 
                    zcr[:basic_min_length],
                    None,  # F0 not used for classification
                    vol_threshold=silence_threshold,
                    zcr_threshold=voiced_zcr_threshold,  # Use the voiced_zcr_threshold here, not zcr_threshold
                    ste_threshold=ste_threshold
                )
                
                # F0 estimation settings
                col1, col2 = st.columns(2)
                with col1:
                    f0_min = st.slider("Min F0 (Hz)", 50, 200, 80, key="f0_min")
                    f0_method = st.radio("F0 Calculation Method", 
                                        ["Autocorrelation", "AMDF"], 
                                        key="f0_method")
                with col2:
                    f0_max = st.slider("Max F0 (Hz)", 200, 800, 400, key="f0_max")
                    # Add a button to compare both methods
                    compare_methods = st.checkbox("Compare both methods", key="compare_methods")
                
                # Calculate F0 based on selected method
                if f0_method == "Autocorrelation":
                    f0 = estimate_f0(autocorr, sample_rate, frame_length, f0_min, f0_max, 
                                    method="autocorr", voiced_unvoiced=voiced_unvoiced)
                    if compare_methods:
                        f0_amdf = estimate_f0(amdf, sample_rate, frame_length, f0_min, f0_max, 
                                            method="amdf", voiced_unvoiced=voiced_unvoiced)
                else:  # AMDF
                    f0 = estimate_f0(amdf, sample_rate, frame_length, f0_min, f0_max, 
                                    method="amdf", voiced_unvoiced=voiced_unvoiced)
                    if compare_methods:
                        f0_autocorr = estimate_f0(autocorr, sample_rate, frame_length, f0_min, f0_max, 
                                                method="autocorr", voiced_unvoiced=voiced_unvoiced)
                
                # Now we can include f0 in the min_length calculation
                min_length = min(basic_min_length, len(f0))
                
                # Display current classification statistics
                if min_length > 0:
                    vad = voiced_unvoiced[:min_length]  # Ensure we're using the correct length
                    silence_ratio = np.sum(vad == 0) / len(vad) * 100
                    voiced_ratio = np.sum(vad == 1) / len(vad) * 100
                    unvoiced_ratio = np.sum(vad == 2) / len(vad) * 100
                    
                    # Display in columns
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Silent", f"{silence_ratio:.1f}%")
                    with col2:
                        st.metric("Voiced", f"{voiced_ratio:.1f}%") 
                    with col3:
                        st.metric("Unvoiced", f"{unvoiced_ratio:.1f}%")
                else:
                    st.write("No frames available for classification analysis.")

                # Add visualization options using checkboxes
                st.subheader("Visualization Options")
                col1, col2 = st.columns(2)
                with col1:
                    show_silence = st.checkbox("Show Silence Regions", value=True, 
                                            key="show_silence")
                with col2:
                    show_voiced_unvoiced = st.checkbox("Show Voiced/Unvoiced Classification", value=True, 
                                                    key="show_voiced_unvoiced")
                    
                # Use checkbox values to determine what to display
                display_silence = silence_regions if show_silence else None
                display_voiced = voiced_unvoiced if show_voiced_unvoiced else None

                # Plot waveform with selected regions
                st.subheader("Audio Waveform with Classification")
                fig = plot_waveform(audio_data, sample_rate, display_silence, display_voiced, frame_length, frame_step)
                st.pyplot(fig)
                
                # Ensure all frame feature arrays have consistent lengths for plotting
                min_plot_len = min(len(frame_time), len(volume), len(ste), len(zcr), len(f0))
                t_plot = frame_time[:min_plot_len]
                vol_plot = volume[:min_plot_len]
                ste_plot = ste[:min_plot_len]
                zcr_plot = zcr[:min_plot_len]
                f0_plot = f0[:min_plot_len]
                
                # Plot frame features
                st.subheader("Frame-Level Features")
                
                if compare_methods:
                    # Create two plots to compare methods
                    st.write("Comparison of F0 estimation methods:")
                    
                    # Ensure secondary F0 array has correct length
                    if f0_method == "Autocorrelation":
                        f0_alt = f0_amdf[:min_plot_len] if len(f0_amdf) > min_plot_len else f0_amdf
                    else:
                        f0_alt = f0_autocorr[:min_plot_len] if len(f0_autocorr) > min_plot_len else f0_autocorr
                    
                    # Plot with primary method
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write(f"F0 using {f0_method}:")
                        fig = plt.figure(figsize=(10, 4))
                        plt.plot(t_plot, f0_plot)
                        plt.xlabel('Time (s)')
                        plt.ylabel('F0 (Hz)')
                        plt.grid(True)
                        st.pyplot(fig)
                    
                    with col2:
                        alt_method = "AMDF" if f0_method == "Autocorrelation" else "Autocorrelation"
                        st.write(f"F0 using {alt_method}:")
                        fig = plt.figure(figsize=(10, 4))
                        plt.plot(t_plot, f0_alt)
                        plt.xlabel('Time (s)')
                        plt.ylabel('F0 (Hz)')
                        plt.grid(True)
                        st.pyplot(fig)
                else:
                    # Plot all frame features
                    fig, axs = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
                    
                    # Volume
                    axs[0].plot(t_plot, vol_plot)
                    axs[0].set_ylabel('Volume')
                    axs[0].grid(True)
                    
                    # STE
                    axs[1].plot(t_plot, ste_plot)
                    axs[1].set_ylabel('STE')
                    axs[1].grid(True)
                    
                    # ZCR
                    axs[2].plot(t_plot, zcr_plot)
                    axs[2].set_ylabel('ZCR')
                    axs[2].grid(True)
                    
                    # F0
                    axs[3].plot(t_plot, f0_plot)
                    axs[3].set_ylabel('F0 (Hz)')
                    axs[3].grid(True)
                    
                    plt.xlabel('Time (s)')
                    plt.tight_layout()
                    st.pyplot(fig)
                
                # Add example visualization of autocorrelation and AMDF
                with st.expander("View Example Frame Analysis"):
                    # Find a good frame with non-zero F0 to show
                    voiced_frames = np.where(f0_plot > 0)[0]
                    
                    if len(voiced_frames) > 0:
                        # Use a frame from the middle of the voiced section
                        frame_idx = voiced_frames[len(voiced_frames) // 2]
                        frame_idx = min(frame_idx, len(frames) - 1)  # Ensure within bounds
                        
                        fig, axs = plt.subplots(3, 1, figsize=(10, 10))
                        
                        # Original frame waveform
                        axs[0].plot(frames[frame_idx])
                        axs[0].set_title(f"Frame #{frame_idx} Waveform")
                        axs[0].grid(True)
                        
                        # Autocorrelation
                        ax_len = min(max_lag, len(autocorr[frame_idx]))
                        axs[1].plot(autocorr[frame_idx, :ax_len])
                        f0_val = f0_plot[frame_idx] if frame_idx < len(f0_plot) else 0
                        axs[1].set_title(f"Autocorrelation (F0 = {f0_val:.1f} Hz)")
                        axs[1].grid(True)
                        
                        # AMDF
                        amdf_len = min(max_lag, len(amdf[frame_idx]))
                        axs[2].plot(amdf[frame_idx, :amdf_len])
                        axs[2].set_title("AMDF")
                        axs[2].grid(True)
                        axs[2].invert_yaxis()  # Invert to show valleys as peaks
                        
                        plt.tight_layout()
                        st.pyplot(fig)
                    else:
                        st.write("No voiced frames detected for visualization.")
                
                # Make features visualization more detailed
                with st.expander("View Detailed Feature Analysis"):
                    if min_length > 0:
                        # Define frame_time_short before using it
                        frame_time_short = frame_time[:min_length]
                        
                        fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
                        
                        # 1. Plot ZCR with the threshold line
                        axs[0].plot(frame_time_short, zcr[:min_length], 'r-')
                        axs[0].axhline(y=voiced_zcr_threshold, color='black', linestyle='--', alpha=0.7)
                        axs[0].text(frame_time_short[-1]*0.85, voiced_zcr_threshold*1.1, 
                                f'ZCR Threshold = {voiced_zcr_threshold}', fontsize=9)
                        axs[0].set_title("Zero Crossing Rate (High ZCR → Unvoiced)")
                        axs[0].set_ylabel("ZCR")
                        axs[0].grid(True)
                        
                        # 2. Plot STE with the threshold line
                        axs[1].plot(frame_time_short, volume[:min_length]**2, 'g-')
                        axs[1].axhline(y=ste_threshold, color='black', linestyle='--', alpha=0.7)
                        axs[1].text(frame_time_short[-1]*0.85, ste_threshold*1.1, 
                                f'Energy Threshold = {ste_threshold}', fontsize=9)
                        axs[1].set_title("Short Time Energy (Low STE → Unvoiced)")
                        axs[1].set_ylabel("Energy")
                        axs[1].grid(True)
                        
                        # 3. Plot classification result
                        axs[2].scatter(frame_time_short, voiced_unvoiced[:min_length], c=voiced_unvoiced[:min_length], 
                                    cmap='viridis', marker='o', alpha=0.7)
                        axs[2].set_xlabel("Time (s)")
                        axs[2].set_ylabel("Class")
                        axs[2].set_yticks([0, 1, 2])
                        axs[2].set_yticklabels(['Silent', 'Voiced', 'Unvoiced'])
                        axs[2].set_title("Classification Result")
                        axs[2].grid(True)
                        
                        plt.tight_layout()
                        st.pyplot(fig)
                    else:
                        st.write("No frames available for detailed analysis.")
                
                # Frame-level statistics at the bottom
                st.subheader("Frame-Level Statistics")
                col1, col2 = st.columns(2)
                
                with col1:
                    non_zero_f0 = f0_plot[f0_plot > 0]
                    if len(non_zero_f0) > 0:
                        st.write(f"Average F0: {np.mean(non_zero_f0):.2f} Hz")
                        st.write(f"Min F0: {np.min(non_zero_f0):.2f} Hz")
                        st.write(f"Max F0: {np.max(non_zero_f0):.2f} Hz")
                        st.write(f"F0 Method: {f0_method}")
                    else:
                        st.write("No fundamental frequency detected.")
                
                with col2:
                    st.write(f"Average Volume: {np.mean(vol_plot):.4f}")
                    st.write(f"Average ZCR: {np.mean(zcr_plot):.4f}")
                    st.write(f"Silence Percentage: {np.mean(sr[:min_plot_len])*100:.2f}%")
                    
                    # Voice ratios (use only up to min_length)
                    if min_length > 0:
                        vad = voiced_unvoiced
                        silence_ratio = np.sum(vad == 0) / len(vad)
                        voiced_ratio = np.sum(vad == 1) / len(vad)
                        unvoiced_ratio = np.sum(vad == 2) / len(vad)
                        
                        st.write(f"Voiced: {voiced_ratio*100:.2f}%")
                        st.write(f"Unvoiced: {unvoiced_ratio*100:.2f}%")
                        st.write(f"Frame Overlap: {overlap_percent}%")
            
            # Tab 2: Clip Analysis
            with tab2:
                st.header("Clip-Level Analysis")
                
                # Obliczanie cech na poziomie klipu
                vstd = calculate_vstd(volume)
                vdr = calculate_vdr(volume)
                vu = calculate_vu(volume)
                lster = calculate_lster(ste, frame_length, sample_rate, frame_step)
                zstd = calculate_zstd(zcr)
                hzcrr = calculate_hzcrr(zcr)
                
                features_dict = {
                    'VSTD': vstd,
                    'VDR': vdr, 
                    'VU': vu,
                    'LSTER': lster,
                    'ZSTD': zstd,
                    'HZCRR': hzcrr
                }

                # Get classification results and visualization
                classification_results = integrate_classification_to_app(features_dict)
                fig = visualize_classification_result(features_dict)

                # Display results
                st.subheader("Speech/Music Classification")
                st.write(f"**Classification: {classification_results['classification']}**")
                st.write(f"Confidence: {classification_results['confidence']:.2f}")
                st.pyplot(fig)

                # Display feature analysis
                st.subheader("Feature Analysis")
                for analysis in classification_results['analysis']['feature_analysis']:
                    st.write(analysis)
            
            # Tab 3: Statistics & Export
            with tab3:
                st.header("All Statistics")
                
                # Create a comprehensive statistics dictionary
                all_stats = {
                    # Frame-level statistics
                    "Average Volume": np.mean(volume),
                    "Min Volume": np.min(volume),
                    "Max Volume": np.max(volume),
                    "Volume Std Dev": np.std(volume),
                    
                    "Average STE": np.mean(ste),
                    "Min STE": np.min(ste),
                    "Max STE": np.max(ste),
                    
                    "Average ZCR": np.mean(zcr),
                    "Min ZCR": np.min(zcr),
                    "Max ZCR": np.max(zcr),
                    
                    "Silence Percentage": np.mean(sr) * 100,
                    "Number of Silence Regions": len(silence_regions),
                    
                    # F0 statistics
                    "F0 Method": f0_method,
                    "Average F0 (non-zero)": np.mean(f0[f0 > 0]) if np.any(f0 > 0) else 0,
                    "Min F0 (non-zero)": np.min(f0[f0 > 0]) if np.any(f0 > 0) else 0,
                    "Max F0 (non-zero)": np.max(f0[f0 > 0]) if np.any(f0 > 0) else 0,
                    "F0 Detection Rate": np.sum(f0 > 0) / len(f0) * 100,
                    
                    # Clip-level statistics
                    "VSTD": vstd,
                    "VDR": vdr,
                    "VU": vu,
                    "LSTER": lster,
                    "ZSTD": zstd,
                    "HZCRR": hzcrr,
                    
                    # Frame information
                    "Frame Length (ms)": frame_length_ms,
                    "Frame Overlap (%)": overlap_percent,
                    "Frame Step (ms)": frame_step / sample_rate * 1000
                }
                
                # Display all statistics in a table
                stats_df = pd.DataFrame(list(all_stats.items()), columns=['Statistic', 'Value'])
                st.dataframe(stats_df, use_container_width=True)
                
                # Export buttons
                st.subheader("Export Statistics")
                col1, col2 = st.columns(2)
                
                # Base filename
                base_filename = os.path.splitext(os.path.basename(tmp_file_path))[0]
                
                with col1:
                    if st.button("Export as CSV"):
                        csv_path = f"{base_filename}_stats.csv"
                        with open(csv_path, 'w', newline='') as csvfile:
                            writer = csv.writer(csvfile)
                            writer.writerow(['Statistic', 'Value'])
                            for stat, value in all_stats.items():
                                writer.writerow([stat, f"{value:.6f}" if isinstance(value, float) else value])
                        st.success(f"Statistics saved to {csv_path}")
                
                with col2:
                    if st.button("Export as TXT"):
                        txt_path = f"{base_filename}_stats.txt"
                        with open(txt_path, 'w') as txtfile:
                            txtfile.write("Audio Signal Analysis Statistics\n")
                            txtfile.write("===============================\n\n")
                            
                            # Frame-level statistics
                            txtfile.write("Frame-Level Statistics:\n")
                            txtfile.write("-----------------------\n")
                            for stat, value in all_stats.items():
                                if stat.startswith(("Average", "Min", "Max", "Volume", "STE", "ZCR", "Silence", "Number", "F0")):
                                    if isinstance(value, float):
                                        txtfile.write(f"{stat}: {value:.6f}\n")
                                    else:
                                        txtfile.write(f"{stat}: {value}\n")
                            
                            # Clip-level statistics
                            txtfile.write("\nClip-Level Statistics:\n")
                            txtfile.write("---------------------\n")
                            for stat, value in all_stats.items():
                                if stat in ["VSTD", "VDR", "VU", "LSTER (direct)", "LSTER (frame)", "ZSTD", "HZCRR"]:
                                    txtfile.write(f"{stat}: {value:.6f}\n")
                            
                            # Frame settings
                            txtfile.write("\nFrame Settings:\n")
                            txtfile.write("--------------\n")
                            for stat, value in all_stats.items():
                                if stat in ["Frame Length (ms)", "Frame Overlap (%)", "Frame Step (ms)"]:
                                    txtfile.write(f"{stat}: {value:.2f}\n")
                        
                        st.success(f"Statistics saved to {txt_path}")
        
        except Exception as e:
            st.error(f"Error during audio analysis: {str(e)}")
            st.error(f"Error details: {type(e).__name__}")
        
        finally:
            # Clean up temporary file
            if os.path.exists(tmp_file_path):
                os.unlink(tmp_file_path)
    else:
        st.info("Please upload a WAV file to begin analysis.")
    
    # App info in sidebar
    st.sidebar.markdown("---")
    st.sidebar.info(
        "This app analyzes audio signals in the time domain, "
        "extracting both frame-level and clip-level features."
    )

if __name__ == "__main__":
    main()
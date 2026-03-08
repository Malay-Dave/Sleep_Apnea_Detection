# Sleep Apnea Detection from Multimodal Sensor Data

This project implements a 1D CNN and Random Forest pipeline to detect sleep apnea events using Nasal Flow, Thoracic, and SpO2 sensors.

## 📁 Project Structure
- `scripts/`: Data preprocessing, 1D CNN training, and visualization.
- `datasets/Visualizations/`: Generated PDF reports showing patient signal windows.
- `requirement.txt`: Library dependencies.

## 📊 Methodology
- **Segmentation:** 30s windows with 50% overlap.
- **Evaluation:** Leave-One-Participant-Out (LOPO) Cross-Validation.
- **Goal:** Prioritizing **Recall** for clinical safety.
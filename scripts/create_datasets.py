import argparse
import pandas as pd
import os
from scipy.signal import butter, filtfilt,resample

def find_path(folder_path, keyword):
    
    for i in os.listdir(folder_path):
        i_lower = i.lower()
        k_lower = keyword.lower()
        
        if k_lower == 'flow' and 'event' in i_lower:
            continue
            
        if k_lower in i_lower:
            return os.path.join(folder_path, i)
            
def normal_sensor(filepath):
    
    df = pd.read_csv(filepath, skiprows=7, sep=';', names=['timestamp', 'value'])
    
    df['timestamp'] = df['timestamp'].str.strip()
    
    df['timestamp'] = pd.to_datetime(df['timestamp'], format='%d.%m.%Y %H:%M:%S,%f')
    
    return df[['timestamp', 'value']]

def load_flow_events(filepath):
    events = []
    
    with open(filepath, 'r') as f:
        lines = f.readlines()
        
    for line in lines[5:]:
        line = line.strip()
        if not line:
            continue
            
        parts = line.split(';')
        if len(parts) >= 3:
            time_range = parts[0].strip()  
            duration = float(parts[1].strip())
            label = parts[2].strip()
            
            date_str, times = time_range.split(' ')
            start_time_str, end_time_str = times.split('-')
            
            start_dt = pd.to_datetime(f"{date_str} {start_time_str}", format='%d.%m.%Y %H:%M:%S,%f')
            end_dt = pd.to_datetime(f"{date_str} {end_time_str}", format='%d.%m.%Y %H:%M:%S,%f')
            
            # Edge case handling: If the event crosses midnight, the end time will appear to be 
            # earlier than the start time. We must add 1 day to the end time.
            if end_dt < start_dt:
                end_dt += pd.Timedelta(days=1)
                
            events.append({
                'start_time': start_dt,
                'end_time': end_dt,
                'duration': duration,
                'label': label
            })
            
    return pd.DataFrame(events)

def bandpass_filter(data, fs=32, lowcut=0.17, highcut=0.4, order=4):
    nyquist = 0.5 * fs
    b, a = butter(order, [lowcut / nyquist, highcut / nyquist], btype='band')
    return filtfilt(b, a, data)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-in_dir", type=str, required=True)
    parser.add_argument("-out_dir", type=str, required=True)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    dataset_rows = []
    
    fs = 32 
    window_length = 30 
    window_samples = window_length * fs  
    step_samples = int(15 * fs)          

    for participant in os.listdir(args.in_dir):
        p_dir = os.path.join(args.in_dir, participant)
        if not os.path.isdir(p_dir): continue
        print(f"Processing {participant}...")

        nasal_df = normal_sensor(find_path(p_dir, 'flow'))
        thoracic_df = normal_sensor(find_path(p_dir, 'thorac'))
        spo2_df = normal_sensor(find_path(p_dir, 'spo2'))
        events_df = load_flow_events(find_path(p_dir, 'event'))

        global_zero = nasal_df['timestamp'].iloc[0]
        nasal_df['timestamp'] = (nasal_df['timestamp'] - global_zero).dt.total_seconds()
        events_df['start_time'] = (events_df['start_time'] - global_zero).dt.total_seconds()
        events_df['end_time'] = (events_df['end_time'] - global_zero).dt.total_seconds()
        timestamps = nasal_df['timestamp'].values

        flow_clean = bandpass_filter(nasal_df['value'].values, fs=fs)
        thorac_clean = bandpass_filter(thoracic_df['value'].values, fs=fs)
        
        spo2_raw = spo2_df['value'].values
        spo2_resampled = resample(spo2_raw, len(flow_clean))

        for j in range(0, len(flow_clean) - window_samples + 1, step_samples):
            start_time = timestamps[j]
            end_time = timestamps[j + window_samples - 1]
            
            window_flow = flow_clean[j : j + window_samples]
            window_thorac = thorac_clean[j : j + window_samples]
            window_spo2 = spo2_resampled[j : j + window_samples]
            
            window_label = "Normal"
            for k, event in events_df.iterrows():
                overlap_start = max(start_time, event['start_time'])
                overlap_end = min(end_time, event['end_time'])
                overlap_duration = max(0, overlap_end - overlap_start)
                
                if overlap_duration > (window_length / 2):
                    window_label = event['label']
                    break 
            
            row_dict = {}
            for i in range(window_samples):
                row_dict[f'flow_{i}'] = window_flow[i]
                row_dict[f'thorac_{i}'] = window_thorac[i]
                row_dict[f'spo2_{i}'] = window_spo2[i]
                
            row_dict['label'] = window_label
            row_dict['subject'] = participant
            dataset_rows.append(row_dict)

    output_path = os.path.join(args.out_dir, 'final_dataset.csv')
    pd.DataFrame(dataset_rows).to_csv(output_path, index=False)
    print(f"\nDone. Processed dataset saved to: {output_path}")
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import os
from matplotlib.backends.backend_pdf import PdfPages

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
    """
    Custom parser for Flow-Events.txt because the timestamps are formatted as ranges:
    DD.MM.YYYY HH:MM:SS,fff-HH:MM:SS,fff; duration; label; stage
    """
    events = []
    
    with open(filepath, 'r') as f:
        lines = f.readlines()
        
    # The actual data starts after the 5th line
    for line in lines[5:]:
        line = line.strip()
        if not line:
            continue
            
        parts = line.split(';')
        if len(parts) >= 3:
            time_range = parts[0].strip()  # "30.05.2024 23:48:45,119-23:49:01,408"
            duration = float(parts[1].strip())
            label = parts[2].strip()
            
            # Split the date from the time range
            date_str, times = time_range.split(' ')
            start_time_str, end_time_str = times.split('-')
            
            # Combine date with start and end times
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

def plot_signals(nasal,thoracic,spo2,events,pdf_path):
    fig,axes=plt.subplots(3,1,figsize=(15,10),sharex=True)

    axes[0].plot(nasal['timestamp'], nasal['value'], color='blue', alpha=0.7)
    axes[0].set_title('Nasal Airflow (32 Hz)')
    axes[0].set_ylabel('Amplitude')

    # Plot Thoracic Movement
    axes[1].plot(thoracic['timestamp'], thoracic['value'], color='green', alpha=0.7)
    axes[1].set_title('Thoracic Movement (32 Hz)')
    axes[1].set_ylabel('Amplitude')

    # Plot SpO2
    axes[2].plot(spo2['timestamp'], spo2['value'], color='red', alpha=0.7)
    axes[2].set_title('SpO2 (4 Hz)')
    axes[2].set_ylabel('Percentage (%)')
    axes[2].set_xlabel('Time (seconds)')

    for _, row in events.iterrows():
        for ax in axes:
            ax.axvspan(row['start_time'], row['end_time'], color='orange', alpha=0.3, label='Event')

    # Deduplicate legend
    handles, labels = axes[0].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    axes[0].legend(by_label.values(), by_label.keys(), loc='upper right')

    plt.tight_layout()
    
    with PdfPages(pdf_path) as pdf:
        pdf.savefig(fig)
    plt.close()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("-name", type=str, required=True)
    args = parser.parse_args()

    print(f"Loading Data from {args.name}.....")
    
    # 1. Use the helper function to smartly find the files, regardless of the date
    flow_file = find_path(args.name, 'flow')
    thorac_file = find_path(args.name, 'thorac')
    spo2_file = find_path(args.name, 'spo2')
    events_file = find_path(args.name, 'event')

    # 2. Load the data using your custom parsers and the dynamically found file paths
    nasal = normal_sensor(flow_file)
    thoracic = normal_sensor(thorac_file)
    spo2 = normal_sensor(spo2_file)
    events = load_flow_events(events_file)

    # 3. Establish "Time Zero"
    global_start_time = nasal['timestamp'].iloc[0]

    # 4. Convert to Seconds from start
    nasal['timestamp'] = (nasal['timestamp'] - global_start_time).dt.total_seconds()
    thoracic['timestamp'] = (thoracic['timestamp'] - global_start_time).dt.total_seconds()
    spo2['timestamp'] = (spo2['timestamp'] - global_start_time).dt.total_seconds()
    
    events['start_time'] = (events['start_time'] - global_start_time).dt.total_seconds()
    events['end_time'] = (events['end_time'] - global_start_time).dt.total_seconds()

    # 5. Plot and save
    target_path= os.path.join('..','datasets','Visualizations')
    #os.makedirs(target_path, exist_ok=True)
    participant_id = os.path.basename(os.path.normpath(args.name))
    pdf_path = os.path.join(target_path, f"{participant_id}_visualization.pdf")
    
    print("Generating plots...")
    plot_signals(nasal, thoracic, spo2, events, pdf_path)
    
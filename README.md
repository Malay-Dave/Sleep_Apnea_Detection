Developed a multimodal time-series classification pipeline to detect Apnea/Hypopnea events using Nasal Flow, Thoracic Movement (32Hz), and SpO2 (4Hz) sensor feed

Implemented sliding window segmentation with 50% overlap and performed linear interpolation resampling to synchronize asynchronous sensors onto a common temporal grid.

Used Random Forest Algorithm to Detect Apnea/Hypopnea.

Applied Leave-One-Participant-Out (LOPO) Cross-Validation

Project Structure:
Project Root/ 
|
|-- Data/
|   |-- AP01/
|       |-- nasal_airflow.txt
|       |-- thoracic_movement.txt
|       |-- spo2.txt
|       |-- flow_events.csv
|       |-- sleep_profile.csv
|        . . . . . . . . 
|        . . . . . . . . 
|
|-- Visualizations/
|   |-- AP01_visualization.pdf
|   ... 
|
|-- Dataset/
|   |-- final_dataset.csv
|
|-- models/
|   |-- train_model.py
-- scripts/
|   |-- vis.py
|   |-- create_dataset.py
|   |-- train_model.py
--requirement.txt

TO create visulization pdf run this command 
 python vis.py -name "{path_to_data}" 
 eg.  python vis.py -name "..\datasets\Data\AP04" (for windows)

To create dataset for training use this 
 python create_datasets.py -in_dir "..\datasets\Data" -out_dir "..\datasets\Dataset" (for windows)

To train the model run this 
 python train_model.py -dataset "..\datasets\Dataset\final_dataset.csv" (after running create dataset) (for windows)

here is the metrics 
<img width="1461" height="806" alt="image" src="https://github.com/user-attachments/assets/c98a75a3-6369-46cf-b100-f0a6ee5d081e" />


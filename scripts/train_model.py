import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
import pandas as pd
import numpy as np
import argparse
from sklearn.model_selection import LeaveOneGroupOut
import warnings

warnings.filterwarnings("ignore")

    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-dataset", type=str, required=True)
    args = parser.parse_args()

    path = args.dataset
    
    print(f"Loading dataset from: {path}...")
    df = pd.read_csv(path) 
    # 1. Separate Features (X), Labels (y), and Subjects
    X = df.drop(columns=['label', 'subject']).values
    y = df['label'].values
    groups = df['subject'].values

    # 2. Initialize Model and Cross-Validation
    # Random Forest with 100 trees, balanced weights for the rare apneas
    model = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
    logo = LeaveOneGroupOut()

    metrics = {'acc': [], 'prec': [], 'rec': []}
    all_y_true, all_y_pred = [], []

    print("\nStarting Leave-One-Participant-Out Cross Validation...")
    
    for fold, (train_idx, test_idx) in enumerate(logo.split(X, y, groups)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        test_subject = groups[test_idx][0]
        print(f"\n--- Fold {fold+1}: Testing on unseen patient {test_subject} ---")
        
        # Train and Predict
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        # Track for overall matrix
        all_y_true.extend(y_test)
        all_y_pred.extend(y_pred)
        
        # Calculate scores
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        
        metrics['acc'].append(acc)
        metrics['prec'].append(prec)
        metrics['rec'].append(rec)
        
        print(f"Accuracy: {acc:.3f} | Precision: {prec:.3f} | Recall: {rec:.3f}")

    # 3. Final Report
    print(f"Mean Accuracy:  {np.mean(metrics['acc']):.3f}")
    print(f"Mean Precision: {np.mean(metrics['prec']):.3f}")
    print(f"Mean Recall:    {np.mean(metrics['rec']):.3f}")
    
    print("\nOverall Confusion Matrix:")
    labels = np.unique(y)
    cm = confusion_matrix(all_y_true, all_y_pred, labels=labels)
    print(pd.DataFrame(cm, index=[f"True {l}" for l in labels], columns=[f"Pred {l}" for l in labels]))

import pandas as pd
import joblib
from sentence_transformers import SentenceTransformer
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import os
import numpy as np

# 1. Load the SYNTHETIC Data
print("🧠 Loading Synthetic Brain Data...")
if not os.path.exists('dataset/synthetic_dataset.csv'):
    print("❌ ERROR: Please run generator.py first!")
    exit()
    
df = pd.read_csv('dataset/synthetic_dataset.csv')

# 2. Vectorize (The Heavy Lifting)
# This converts 5,000 sentences into mathematical meaning-vectors.
print("Encoding 5,000 cases (this may take a minute)...")
# We use a slightly larger, better model for robust training
encoder = SentenceTransformer('all-MiniLM-L12-v2') 
X = encoder.encode(df['text'].tolist(), show_progress_bar=True)
y = df['label']

# 3. Train Classifier
print("Training Support Vector Machine...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

# C=10 gives the model more flexibility to fit complex patterns
clf = SVC(C=10, probability=True, kernel='rbf')
clf.fit(X_train, y_train)

acc = accuracy_score(y_test, clf.predict(X_test))
print(f"✅ Model Validation Accuracy: {acc * 100:.2f}%")

# 4. Build & Save Artifacts
print("Building reference tables & saving...")
output_folder = 'model_robust'
os.makedirs(output_folder, exist_ok=True)

# Load original files for the "Answer Key"
desc_df = pd.read_csv('dataset/symptom_Description.csv')
prec_df = pd.read_csv('dataset/symptom_precaution.csv')
sev_df = pd.read_csv('dataset/Symptom-severity.csv')

description_dict = dict(zip(desc_df['Disease'], desc_df['Description']))
severity_dict = dict(zip(sev_df['Symptom'], sev_df['weight']))

precaution_dict = {}
for index, row in prec_df.iterrows():
    # Get precautions and clean out NaNs
    p_list = [str(row[f'Precaution_{i}']).strip() for i in range(1, 5) if pd.notna(row[f'Precaution_{i}'])]
    # Capitalize first letters for neatness
    p_list = [p.capitalize() for p in p_list if p]
    precaution_dict[row['Disease']] = p_list

# Save everything the bot needs
joblib.dump(clf, os.path.join(output_folder, 'classifier.pkl'))
joblib.dump(description_dict, os.path.join(output_folder, 'description_dict.pkl'))
joblib.dump(precaution_dict, os.path.join(output_folder, 'precaution_dict.pkl'))
joblib.dump(severity_dict, os.path.join(output_folder, 'severity_dict.pkl'))

print(f"✅ ROBUST MODEL SAVED to '{output_folder}/'")
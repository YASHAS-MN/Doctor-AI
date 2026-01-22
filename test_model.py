import pandas as pd
import joblib
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import os

# 1. Load the Dataset
print("📊 Loading Dataset...")
if not os.path.exists('dataset/synthetic_dataset.csv'):
    print("❌ ERROR: synthetic_dataset.csv not found!")
    exit()

df = pd.read_csv('dataset/synthetic_dataset.csv')

# 2. Load the Encoder
print("🔤 Loading Encoder...")
encoder = SentenceTransformer('all-MiniLM-L12-v2')

# 3. Encode the Data
print("⚙️ Encoding text data (this may take a moment)...")
X = encoder.encode(df['text'].tolist(), show_progress_bar=True)
y = df['label']

# 4. Split the Data (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 5. Load the Trained Model
print("🧠 Loading Trained Model...")
if not os.path.exists('model_robust/classifier.pkl'):
    print("❌ ERROR: Trained model not found in model_robust/!")
    exit()

clf = joblib.load('model_robust/classifier.pkl')

# 6. Make Predictions
print("🔮 Making Predictions...")
y_pred = clf.predict(X_test)

# 7. Calculate Metrics
print("\n" + "="*60)
print("📈 MODEL EVALUATION METRICS")
print("="*60)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

print(f"\n✅ Accuracy:  {accuracy * 100:.2f}%")
print(f"✅ Precision: {precision * 100:.2f}%")
print(f"✅ Recall:    {recall * 100:.2f}%")
print(f"✅ F1-Score:  {f1 * 100:.2f}%")

# 8. Per-Disease Metrics
print("\n" + "="*60)
print("📊 PER-DISEASE METRICS")
print("="*60)
print(classification_report(y_test, y_pred, digits=3))

# 9. Confusion Matrix
print("\n" + "="*60)
print("🔲 CONFUSION MATRIX")
print("="*60)
cm = confusion_matrix(y_test, y_pred)
print(f"Shape: {cm.shape} (41 diseases x 41 diseases)")
print("\nTop 10 Most Confused Diseases:")

# Find the top misclassifications
errors = []
for i in range(len(cm)):
    for j in range(len(cm)):
        if i != j:  # Off-diagonal (errors)
            errors.append((cm[i][j], i, j))

errors.sort(reverse=True)
for count, true_idx, pred_idx in errors[:10]:
    if count > 0:
        disease_labels = df['label'].unique()
        true_disease = disease_labels[true_idx]
        pred_disease = disease_labels[pred_idx]
        print(f"  • {true_disease} → {pred_disease}: {int(count)} errors")

# 10. Summary Statistics
print("\n" + "="*60)
print("📋 SUMMARY")
print("="*60)
print(f"Total Test Samples: {len(y_test)}")
print(f"Correct Predictions: {np.sum(y_pred == y_test)}")
print(f"Incorrect Predictions: {np.sum(y_pred != y_test)}")
print(f"Error Rate: {(1 - accuracy) * 100:.2f}%")
print(f"\n🎯 Overall Model Performance: {accuracy * 100:.2f}%")

if accuracy > 0.85:
    print("✨ Excellent Performance!")
elif accuracy > 0.75:
    print("👍 Good Performance!")
elif accuracy > 0.65:
    print("⚠️ Decent Performance - Consider improving!")
else:
    print("❌ Poor Performance - Model needs improvement!")

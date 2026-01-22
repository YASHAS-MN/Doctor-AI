import pandas as pd
import random
import nltk

# Ensure dependencies are present
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')
    nltk.download('omw-1.4')

# 1. Load the "Seed" Data
print("🌱 Loading Seed Data...")
df = pd.read_csv('dataset/dataset.csv')

# 2. Define "The Chaos Engine" (Synonym Map)
# This maps clinical terms to how real people talk.
synonym_map = {
    'itching': ['scratchy skin', 'itchiness', 'skin irritation', 'feeling itchy', 'itches'],
    'skin_rash': ['red spots', 'rash', 'breakout', 'bumps on skin', 'redness'],
    'stomach_pain': ['tummy ache', 'belly pain', 'stomach hurts', 'abdominal cramps', 'gut pain'],
    'vomiting': ['throwing up', 'puking', 'nausea', 'sick to stomach', 'feel like vomiting'],
    'high_fever': ['burning up', 'very hot', 'high temp', 'fever', 'running a temperature'],
    'fatigue': ['tired', 'exhausted', 'drained', 'no energy', 'weakness', 'feel lethargic'],
    'headache': ['head hurts', 'migraine', 'pounding head', 'head pain', 'splitting headache'],
    'cough': ['coughing', 'dry cough', 'bad cough', 'hacking cough'],
    'chest_pain': ['tight chest', 'pain in chest', 'chest pressure', 'heavy chest'],
    'joint_pain': ['aching joints', 'knees hurt', 'elbow pain', 'sore joints', 'stiff joints'],
    'muscle_wasting': ['losing muscle', 'getting weaker', 'muscle loss'],
    'burning_micturition': ['burning pee', 'pain when urinating', 'it hurts to pee'],
    'spotting_ urination': ['spotting pee', 'blood in urine', 'red urine'],
    # You can add more here to make it even smarter!
}

def get_synonym(word):
    """Returns a random synonym or clean original word."""
    clean_word = word.strip().replace('_', ' ')
    if word in synonym_map:
        # 80% chance to use a synonym, 20% to use the clinical term
        if random.random() > 0.2:
            return random.choice(synonym_map[word])
    return clean_word

# 3. The Generator Loop
new_data = []
TARGET_ROWS = 5000  # From 41 to 5000!

print(f"🚀 Generating {TARGET_ROWS} synthetic patient cases...")

diseases = df['Disease'].unique()

for _ in range(TARGET_ROWS):
    # A. Pick a random disease
    disease_name = random.choice(diseases)
    base_row = df[df['Disease'] == disease_name].iloc[0]
    
    # B. Extract valid symptoms
    symptoms = []
    for col in df.columns:
        if col != 'Disease':
            symptom = base_row[col]
            if pd.notna(symptom):
                symptoms.append(symptom)
    
    # C. Apply Distortions (The Learning Pattern)
    
    # Distortion 1: Forgetting (Noise)
    # Patients often forget to mention 1 or 2 symptoms.
    if len(symptoms) >= 3:
        # Keep between 60% and 100% of symptoms
        num_to_keep = random.randint(int(len(symptoms)*0.6), len(symptoms))
        symptoms = random.sample(symptoms, num_to_keep)
        
    # Distortion 2: Human Language (Synonyms)
    human_symptoms = [get_synonym(s) for s in symptoms]
    
    # Distortion 3: Shuffle (Order doesn't matter)
    random.shuffle(human_symptoms)
    
    # D. Create the Training Sentence
    # We join with random connectors, not just commas, for more realism.
    connectors = [', ', ' and ', ', also ', '. ']
    text_input = human_symptoms[0]
    for i in range(1, len(human_symptoms)):
        text_input += random.choice(connectors) + human_symptoms[i]
    
    new_data.append({
        'text': text_input,
        'label': disease_name
    })

# 4. Save the "Big Brain" Dataset
new_df = pd.DataFrame(new_data)
new_df.to_csv('dataset/synthetic_dataset.csv', index=False)

print(f"✅ DONE! Generated 'synthetic_dataset.csv' with {len(new_df)} rows.")
print("--- Sample Generated Data ---")
print(new_df.sample(5)['text'].values)
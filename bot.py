import logging
import joblib
import os
import numpy as np
from telegram import Update
from telegram.ext import ApplicationBuilder, ContextTypes, CommandHandler, MessageHandler, filters
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

# 1. Setup & Security
load_dotenv()
BOT_TOKEN = os.getenv("TELEGRAM_TOKEN")

if not BOT_TOKEN:
    print("❌ FATAL ERROR: 'TELEGRAM_TOKEN' not found in .env file.")
    print("Please create a .env file with: TELEGRAM_TOKEN=your_token_here")
    exit()

# Logging helps you debug in the console
logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO
)

# 2. Load the "Robust Brain"
print("🚀 Loading Dr. AI (Robust Model)...")
model_path = 'model_robust'

try:
    # Must use the SAME model name you used in train.py!
    encoder = SentenceTransformer('all-MiniLM-L12-v2')
    
    # Load artifacts
    classifier = joblib.load(os.path.join(model_path, 'classifier.pkl'))
    description_dict = joblib.load(os.path.join(model_path, 'description_dict.pkl'))
    precaution_dict = joblib.load(os.path.join(model_path, 'precaution_dict.pkl'))
    # We don't strictly need severity_dict for the main logic anymore, 
    # but we can keep it if you want to calculate symptom scores later.
    
    print("✅ System Online. Waiting for patients...")

except Exception as e:
    print(f"❌ Error loading model: {e}")
    print("Did you run 'train.py' successfully?")
    exit()

# 3. Critical Diseases List (Hardcoded Safety Net)
CRITICAL_CONDITIONS = [
    'Heart attack', 'Paralysis (brain hemorrhage)', 'Alcoholic hepatitis', 
    'Pneumonia', 'Tuberculosis', 'Dengue'
]

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_first_name = update.effective_user.first_name
    await update.message.reply_text(
        f"👨‍⚕️ **Hello {user_first_name}, I am Dr. AI.**\n\n"
        "I have been trained on thousands of clinical cases to understand natural language.\n\n"
        "**Tell me how you feel in your own words.**\n"
        "*(Example: 'I have a splitting headache and feel like throwing up')*"
    , parse_mode='Markdown')

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_text = update.message.text
    print(f"\n📩 Patient says: '{user_text}'")

    # A. The Brain (Encode & Predict)
    # Convert text -> Vector -> Probabilities
    user_vector = encoder.encode([user_text])
    probs = classifier.predict_proba(user_vector)[0]
    
    # Get the highest probability and its index
    top_pred_index = np.argmax(probs)
    top_confidence = probs[top_pred_index] * 100
    prediction = classifier.classes_[top_pred_index]

    print(f"🧠 Prediction: {prediction} (Confidence: {top_confidence:.2f}%)")

    # B. The Logic (Filter Weak Predictions)
    
    # LEVEL 1: Total Confusion (< 25%)
    if top_confidence < 25:
        await update.message.reply_text(
            "🤔 **I am not sure.**\n"
            "Your symptoms are too vague for a safe diagnosis.\n\n"
            "Please describe exactly where it hurts or any other changes in your body."
        )
        return

    # LEVEL 2: Uncertainty (25% - 50%)
    # We give a diagnosis, but with a disclaimer.
    confidence_msg = ""
    if top_confidence < 50:
        confidence_msg = f"⚠️ _Note: I am only {int(top_confidence)}% sure about this._\n\n"

    # C. Fetch Details
    desc = description_dict.get(prediction, "No description available.")
    precautions = precaution_dict.get(prediction, ["Consult a doctor immediately."])
    
    # Format precautions nicely
    precaution_text = "\n".join([f"• {p}" for p in precautions])

    # D. Build Response
    response = (
        f"🩺 **Diagnosis:** {prediction}\n"
        f"{confidence_msg}"
        f"📖 **Overview:** {desc}\n\n"
        f"🛡️ **Recommended Actions:**\n{precaution_text}"
    )

    # E. Critical Warning (Override)
    if prediction in CRITICAL_CONDITIONS:
        response += "\n\n🚨 **URGENT WARNING:** This is a potentially serious condition. Please visit a hospital immediately."

    await update.message.reply_text(response, parse_mode='Markdown')

if __name__ == '__main__':
    app = ApplicationBuilder().token(BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.TEXT & (~filters.COMMAND), handle_message))
    
    print("Bot is polling...")
    app.run_polling()
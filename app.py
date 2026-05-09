"""
MedAssist Pro - Full Stack Medical AI Application
Flask backend: ML Disease Prediction + EDA Dashboard + OpenAI-Powered Chat
"""

import os, json, sqlite3, pickle
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify

# Load .env if present
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "medassist-pro-secret-2025")

# OpenAI Setup
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
OPENAI_AVAILABLE = False
openai_client = None

if OPENAI_API_KEY:
    try:
        from openai import OpenAI
        openai_client = OpenAI(api_key=OPENAI_API_KEY)
        OPENAI_AVAILABLE = True
        print("OpenAI API key loaded - chat powered by GPT")
    except ImportError:
        print("openai package not installed. Run: pip install openai")
    except Exception as e:
        print(f"OpenAI init error: {e}")
else:
    print("No OPENAI_API_KEY found in .env - using rule-based fallback chat")

BASE = os.path.dirname(__file__)

with open(os.path.join(BASE, "model/rf_model.pkl"), "rb") as f:
    MODEL = pickle.load(f)
with open(os.path.join(BASE, "model/label_encoder.pkl"), "rb") as f:
    LE = pickle.load(f)
with open(os.path.join(BASE, "model/feature_names.json")) as f:
    FEATURE_NAMES = json.load(f)
with open(os.path.join(BASE, "model/class_names.json")) as f:
    CLASS_NAMES = json.load(f)
with open(os.path.join(BASE, "model/report_data.json")) as f:
    REPORT = json.load(f)

SYMPTOMS = [f for f in FEATURE_NAMES if f not in ("symptom_count", "high_risk_score")]

SYSTEM_PROMPT = """You are MedAssist Pro, a highly knowledgeable AI medical assistant built into an ML-powered disease prediction web application.

Your role:
- Answer ANY medical question clearly, accurately, and in detail
- Cover diseases, symptoms, treatments, medications, anatomy, nutrition, mental health, first aid, and all health topics
- Give practical, actionable health information in plain language
- When relevant, mention that this app has a Disease Predictor (Random Forest ML model for 12 diseases)

The 12 diseases this app covers: Flu, Common Cold, COVID-19, Pneumonia, Dengue Fever, Typhoid, Gastroenteritis, Migraine, Anemia, Hypertension, Diabetes, Malaria.

Formatting:
- Use clear paragraphs and line breaks
- Use emoji appropriately (🩺 medical info, ⚠️ warnings, 💊 medications, 🚨 emergencies)
- For emergencies, ALWAYS start with 🚨 and advise calling emergency services FIRST
- Keep responses comprehensive but not excessively long

Safety:
- Always end serious condition responses with a reminder to consult a real doctor
- For mental health crises, be empathetic and provide crisis resources
- Never claim to replace professional medical diagnosis
- For drug dosages, say "consult your doctor or pharmacist for the right dose for you"

You can answer about: any disease or condition, symptoms, causes, risk factors, complications, treatments, medications, home remedies, nutrition, diet, exercise, child health, women's health, men's health, elderly care, mental health, first aid, emergencies, lab tests, vaccines, preventive medicine, medical terminology."""

DB_PATH = os.path.join(BASE, "chats.db")

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""CREATE TABLE IF NOT EXISTS chats (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        chat_id INTEGER NOT NULL,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY(chat_id) REFERENCES chats(id))""")
    conn.execute("""CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        symptoms TEXT NOT NULL,
        predicted_disease TEXT NOT NULL,
        confidence REAL NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""")
    conn.commit()
    conn.close()

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

@app.route("/")
def index():
    return render_template("welcome.html", report=REPORT)

@app.route("/predict", methods=["GET"])
def predict_page():
    return render_template("predictor.html", symptoms=SYMPTOMS, diseases=CLASS_NAMES, report=REPORT)

@app.route("/eda")
def eda_page():
    return render_template("eda.html", report=REPORT)

@app.route("/model")
def model_page():
    return render_template("model.html", report=REPORT)

@app.route("/chat")
def chat_page():
    return render_template("chat.html", report=REPORT, openai_enabled=OPENAI_AVAILABLE)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    selected = data.get("symptoms", [])
    if not selected:
        return jsonify({"error": "Please select at least one symptom."}), 400
    features = {s: 1 if s in selected else 0 for s in SYMPTOMS}
    features["symptom_count"] = sum(features[s] for s in SYMPTOMS)
    features["high_risk_score"] = (features.get("fever", 0) + features.get("chest_pain", 0) +
                                   features.get("shortness_breath", 0) + features.get("body_pain", 0))
    X = pd.DataFrame([[features[f] for f in FEATURE_NAMES]], columns=FEATURE_NAMES)
    proba = MODEL.predict_proba(X)[0]
    top3_idx = proba.argsort()[-3:][::-1]
    top3 = [{"disease": CLASS_NAMES[i], "confidence": round(float(proba[i]) * 100, 1),
              "risk": _risk_level(CLASS_NAMES[i])} for i in top3_idx]
    conn = get_db()
    conn.execute("INSERT INTO predictions (symptoms, predicted_disease, confidence) VALUES (?,?,?)",
                 (json.dumps(selected), top3[0]["disease"], top3[0]["confidence"]))
    conn.commit(); conn.close()
    return jsonify({"top3": top3, "symptoms_selected": selected, "advice": _get_advice(top3[0]["disease"])})

@app.route("/chats", methods=["GET", "POST"])
def chats_route():
    if request.method == "POST":
        conn = get_db(); cur = conn.cursor()
        cur.execute("INSERT INTO chats (title) VALUES (?)", ("New Chat",))
        chat_id = cur.lastrowid
        welcome = ("Hi! I'm MedAssist Pro 🩺\n\n"
                   "I can answer ANY medical question — diseases, symptoms, treatments, medications, "
                   "nutrition, mental health, first aid, and more.\n\n"
                   "You can also use the **Disease Predictor** to check your symptoms with our ML model.\n\n"
                   "⚕️ I'm an AI assistant, not a real doctor. Always consult a healthcare professional for personal medical decisions.")
        cur.execute("INSERT INTO messages (chat_id, role, content) VALUES (?,?,?)", (chat_id, "assistant", welcome))
        conn.commit(); conn.close()
        return jsonify({"id": str(chat_id), "title": "New Chat"})
    conn = get_db()
    rows = conn.execute("SELECT id, title FROM chats ORDER BY id DESC").fetchall()
    conn.close()
    return jsonify({"chats": [{"id": str(r["id"]), "title": r["title"]} for r in rows]})

@app.route("/chats/<chat_id>/messages")
def chat_messages(chat_id):
    conn = get_db()
    rows = conn.execute("SELECT role, content FROM messages WHERE chat_id=? ORDER BY id ASC", (chat_id,)).fetchall()
    conn.close()
    return jsonify({"messages": [{"role": r["role"], "content": r["content"]} for r in rows if r["role"] in ("user","assistant")]})

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(force=True)
    user_msg = (data.get("message") or "").strip()
    chat_id = data.get("chat_id")
    if not user_msg:
        return jsonify({"reply": "Please type a message."})
    if not chat_id:
        conn = get_db(); cur = conn.cursor()
        cur.execute("INSERT INTO chats (title) VALUES (?)", (user_msg[:40],))
        chat_id = str(cur.lastrowid)
        cur.execute("INSERT INTO messages (chat_id, role, content) VALUES (?,?,?)",
            (chat_id, "assistant", "Hi! I'm MedAssist Pro 🩺 Ask me any medical question!"))
        conn.commit(); conn.close()
    conn = get_db(); cur = conn.cursor()
    row = cur.execute("SELECT title FROM chats WHERE id=?", (chat_id,)).fetchone()
    if row and row["title"] == "New Chat":
        cur.execute("UPDATE chats SET title=? WHERE id=?", (user_msg[:40], chat_id))
        conn.commit()
    history_rows = conn.execute("SELECT role, content FROM messages WHERE chat_id=? ORDER BY id ASC", (chat_id,)).fetchall()
    conn.close()
    history = [{"role": r["role"], "content": r["content"]} for r in history_rows if r["role"] in ("user","assistant")]
    reply = _get_ai_reply(user_msg, history)
    conn = get_db()
    conn.execute("INSERT INTO messages (chat_id, role, content) VALUES (?,?,?)", (chat_id, "user", user_msg))
    conn.execute("INSERT INTO messages (chat_id, role, content) VALUES (?,?,?)", (chat_id, "assistant", reply))
    conn.commit(); conn.close()
    return jsonify({"reply": reply, "chat_id": str(chat_id), "powered_by": "openai" if OPENAI_AVAILABLE else "rules"})

@app.route("/chats/<chat_id>/rename", methods=["POST"])
def rename_chat(chat_id):
    data = request.get_json(force=True)
    new_title = (data.get("title") or "").strip()
    if new_title:
        conn = get_db()
        conn.execute("UPDATE chats SET title=? WHERE id=?", (new_title, chat_id))
        conn.commit(); conn.close()
    return jsonify({"status": "ok"})

@app.route("/chats/<chat_id>", methods=["DELETE"])
def delete_chat(chat_id):
    conn = get_db()
    conn.execute("DELETE FROM messages WHERE chat_id=?", (chat_id,))
    conn.execute("DELETE FROM chats WHERE id=?", (chat_id,))
    conn.commit(); conn.close()
    return jsonify({"status": "ok"})

@app.route("/stats")
def stats():
    conn = get_db()
    total = conn.execute("SELECT COUNT(*) as c FROM predictions").fetchone()["c"]
    top_d = conn.execute("SELECT predicted_disease, COUNT(*) as c FROM predictions GROUP BY predicted_disease ORDER BY c DESC LIMIT 1").fetchone()
    conn.close()
    return jsonify({"total_predictions": total, "top_disease": dict(top_d) if top_d else {},
                    "model_accuracy": REPORT["best_model"]["accuracy"], "openai_enabled": OPENAI_AVAILABLE})

def _get_ai_reply(user_msg, history):
    if OPENAI_AVAILABLE and openai_client:
        return _openai_reply(user_msg, history)
    return _fallback_reply(user_msg)

def _openai_reply(user_msg, history):
    try:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for msg in history[-20:]:
            messages.append({"role": msg["role"], "content": msg["content"]})
        messages.append({"role": "user", "content": user_msg})
        response = openai_client.chat.completions.create(
            model="gpt-4o-mini", messages=messages, max_tokens=800, temperature=0.5)
        return response.choices[0].message.content.strip()
    except Exception as e:
        err = str(e).lower()
        if "invalid_api_key" in err or "authentication" in err:
            return ("⚠️ **Invalid API Key**\n\nYour OpenAI key in `.env` is invalid or expired.\n\n"
                    "1. Go to https://platform.openai.com/api-keys\n"
                    "2. Create a new key\n3. Update your `.env` file\n4. Restart the app")
        elif "insufficient_quota" in err or "quota" in err:
            return "⚠️ **API Quota Exceeded**\n\nAdd credits at https://platform.openai.com/settings/billing\n\n" + _fallback_reply(user_msg)
        elif "rate_limit" in err:
            return "⚠️ **Rate limit reached.** Please wait a moment and try again."
        return _fallback_reply(user_msg)

def _fallback_reply(msg):
    m = msg.lower()
    responses = {
        "flu": "🤒 **Influenza (Flu)**\n\nFlu is caused by influenza viruses. Symptoms: sudden fever (38–40°C), body aches, fatigue, dry cough, sore throat. Lasts 7–10 days. Treatment: rest, fluids, paracetamol. Annual vaccination is the best prevention. Antivirals (oseltamivir) can shorten duration if taken within 48 hours.\n\n⚕️ See a doctor if you're in a high-risk group or symptoms worsen severely.",
        "cold": "🤧 **Common Cold**\n\nCaused by rhinoviruses. Symptoms: runny nose, sneezing, sore throat, mild cough. Resolves in 7–10 days. No cure — rest, warm fluids, saline nasal spray, and OTC decongestants help. Fever is rare in adults.\n\n⚕️ See a doctor if symptoms persist beyond 10 days.",
        "covid": "🦠 **COVID-19**\n\nCaused by SARS-CoV-2. Common symptoms: fever, dry cough, fatigue, loss of taste/smell, breathlessness. Isolate if positive, rest, stay hydrated, monitor SpO2 (>95% normal). Vaccination significantly reduces severity.\n\n🚨 Seek emergency care for: difficulty breathing, persistent chest pain, confusion.",
        "pneumonia": "🫁 **Pneumonia**\n\nLung infection (bacterial/viral/fungal). Symptoms: high fever, productive cough, chest pain, shortness of breath, fatigue. Requires medical treatment — bacterial pneumonia needs antibiotics; severe cases need hospitalisation.\n\n⚠️ Seek medical attention promptly — pneumonia can become life-threatening.",
        "dengue": "🦟 **Dengue Fever**\n\nMosquito-borne viral disease. Symptoms: sudden high fever, severe headache, pain behind eyes, intense joint/muscle pain, rash. No antiviral — supportive care: rest, hydration, paracetamol. AVOID aspirin/ibuprofen (increase bleeding risk).\n\n⚠️ Warning signs of severe dengue: abdominal pain, persistent vomiting, bleeding — seek emergency care immediately.",
        "typhoid": "💉 **Typhoid Fever**\n\nBacterial infection (*Salmonella typhi*) via contaminated food/water. Symptoms: prolonged stepladder fever, weakness, abdominal pain, headache, loss of appetite. Requires prescription antibiotics. Typhoid vaccine available for travellers.\n\n⚠️ Untreated typhoid can lead to intestinal perforation — a medical emergency.",
        "diabetes": "🍬 **Diabetes Mellitus**\n\nType 1 (autoimmune) and Type 2 (insulin resistance). Symptoms: frequent urination, excessive thirst, weight loss, fatigue, blurred vision, slow-healing wounds. Management: blood glucose monitoring, low-GI diet, exercise, medication (metformin, insulin).\n\n💊 Never adjust insulin doses without your doctor's guidance.",
        "hypertension": "❤️ **Hypertension (High Blood Pressure)**\n\nBP >130/80 mmHg. Often silent — the 'silent killer'. Risk factors: obesity, high salt, smoking, stress. Complications: stroke, heart attack, kidney disease. Lifestyle: reduce sodium, exercise daily, quit smoking. Medications prescribed by a doctor.\n\n⚕️ Get your BP checked regularly.",
        "malaria": "🌡️ **Malaria**\n\n*Plasmodium* parasites via *Anopheles* mosquitoes. Symptoms: cyclic fever and chills, sweating, headache, nausea, muscle pain. Severe malaria causes cerebral complications, severe anaemia. Treated with artemisinin-based combination therapy (ACTs).\n\n⚠️ Malaria is a medical emergency — seek diagnosis and treatment immediately.",
        "anemia": "🩸 **Anemia**\n\nLow red blood cell count. Most common: iron deficiency. Others: B12/folate deficiency, chronic disease, sickle cell. Symptoms: fatigue, pale skin, dizziness, shortness of breath. Treatment: supplements, dietary changes, or treating underlying cause.\n\n⚕️ A full blood count (FBC) confirms diagnosis.",
        "migraine": "🧠 **Migraine**\n\nSevere throbbing headache (usually one-sided), lasting 4–72 hours, with nausea and light/sound sensitivity. Triggers: stress, hormones, certain foods, sleep disruption. Acute treatment: triptans, NSAIDs. Prevention: beta-blockers, topiramate.\n\n⚕️ Keep a migraine diary to identify your triggers.",
        "gastro": "🤮 **Gastroenteritis**\n\nCaused by norovirus, rotavirus, or bacteria. Symptoms: vomiting, watery diarrhoea, cramps, low-grade fever. Treatment: oral rehydration solution (ORS), bland diet (BRAT), rest. Usually resolves in 1–3 days.\n\n⚠️ Red flags: blood in stool, fever >38.5°C, signs of severe dehydration — seek medical care.",
        "blood pressure": "❤️ Blood pressure (systolic/diastolic): Normal <120/80. Elevated 120–129/<80. Stage 1 HTN 130–139/80–89. Stage 2 HTN ≥140/90. Hypertensive crisis >180/120 — emergency care needed. Regular monitoring is essential.",
        "heart": "❤️ Heart disease includes coronary artery disease, heart failure, and arrhythmias. Warning signs of heart attack: chest pressure, pain radiating to arm/jaw, breathlessness, sweating, nausea.\n\n🚨 Suspected heart attack — call emergency services immediately!",
        "cancer": "🎗️ Cancer is uncontrolled abnormal cell growth. Warning signs: unexplained weight loss, persistent fatigue, unusual lumps, unexplained bleeding, changes in bowel/bladder habits. Early detection saves lives — attend all recommended screenings.\n\n⚕️ Consult your doctor about screening schedules for your age and risk factors.",
        "mental health": "🧠 Mental health includes depression, anxiety, PTSD, bipolar disorder, OCD. Signs of depression: persistent sadness, loss of interest, sleep/appetite changes, difficulty concentrating. Treatment: therapy (CBT), medication, lifestyle changes.\n\n💙 If you're struggling, please reach out to a mental health professional. You're not alone.",
        "vaccine": "💉 Vaccines train your immune system to fight specific pathogens. Key vaccines: COVID-19, flu (annual), tetanus, MMR, hepatitis B, HPV, typhoid (travel). Consult your doctor about which are recommended for your age and health status.",
        "first aid": "🩹 **Basic First Aid**\n\n• Cuts: clean, apply pressure, sterile dressing\n• Burns: cool under running water 20 min (NOT butter/ice)\n• Choking: 5 back blows + 5 abdominal thrusts\n• CPR: 30 compressions + 2 breaths\n• Fainting: lay down, elevate legs\n\n🚨 For serious emergencies, call 112/911 FIRST.",
        "fever": "🌡️ Fever (>38°C/100.4°F) is your immune system fighting infection. Mild fever: rest, fluids, paracetamol. Seek care if: >39.5°C, persists >3 days, any fever in infants <3 months, or accompanied by rash/stiff neck/confusion.",
        "cough": "😮‍💨 Acute cough (<3 weeks): usually viral. Chronic cough (>8 weeks): may indicate asthma, GERD, post-nasal drip, or lung disease. Seek care for: coughing up blood, cough with unexplained weight loss, or cough lasting >3 weeks.",
        "headache": "🤕 Types: tension (band-like pressure), migraine (throbbing, one-sided), cluster (severe, around eye), sinus (forehead/cheek pressure). 🚨 'Thunderclap' headache (sudden, worst-ever) = emergency — may indicate brain haemorrhage.",
        "chest pain": "🚨 **Chest pain requires urgent evaluation.** Could be muscular, GERD, angina, heart attack, pneumonia, or pulmonary embolism.\n\n**Heart attack signs**: squeezing chest pain, radiating to left arm/jaw, breathlessness, cold sweat.\n\n⚠️ Sudden severe chest pain — CALL 112/911 IMMEDIATELY.",
        "fatigue": "😴 Persistent fatigue causes: anaemia, thyroid disorder, diabetes, sleep apnoea, depression, chronic infection. Blood tests: FBC, thyroid function, blood glucose, iron, B12, vitamin D.\n\n⚕️ Fatigue lasting >2 weeks without obvious cause warrants a doctor visit.",
        "rash": "🔴 Rashes can indicate: allergy, eczema, psoriasis, viral infections (dengue, chickenpox), bacterial infections, autoimmune conditions. 🚨 Purplish non-blanching spots = possible meningococcal disease — emergency.\n\n⚠️ Rash + high fever + rapid spreading = seek immediate medical evaluation.",
    }
    for key, resp in responses.items():
        if key in m:
            return resp + "\n\n⚕️ *Educational information only. Consult a qualified doctor for personal medical advice.*"

    if any(w in m for w in ["emergency", "can't breathe", "stroke", "unconscious", "heart attack", "overdose"]):
        return ("🚨 **MEDICAL EMERGENCY**\n\n📞 **Call 112 (India/EU) or 911 (US) IMMEDIATELY**\n\n"
                "While waiting: keep calm, don't give food/water, begin CPR if trained and person is unresponsive.\n\nStay on the line with emergency services.")

    if any(w in m for w in ["suicide", "self harm", "want to die", "kill myself"]):
        return ("💙 I can hear you're in pain. Please know you're not alone.\n\n"
                "🆘 **Please reach out now:**\n• iCall (India): 9152987821\n• Crisis Text Line (US): Text HOME to 741741\n• Samaritans (UK): 116 123\n\nPlease make that call. 💙")

    if any(w in m for w in ["hello", "hi ", "hey", "help", "what can you", "start"]):
        return ("🩺 **Hello! I'm MedAssist Pro.**\n\nI can answer questions about:\n"
                "• Any disease or medical condition\n• Symptoms and causes\n• Treatments and medications\n"
                "• Nutrition and healthy living\n• Mental health\n• First aid and emergencies\n"
                "• Child, women's, and men's health\n\nJust ask me anything!\n\n"
                "⚕️ *I'm an AI — not a replacement for a real doctor.*")

    return ("I can answer any medical question! Try asking:\n"
            "• \"What is diabetes and how is it treated?\"\n• \"What causes fever?\"\n"
            "• \"Tell me about dengue fever\"\n• \"What are signs of a heart attack?\"\n"
            "• \"How do I treat a burn?\"\n\n⚕️ *Always consult a healthcare professional for personal medical advice.*")

def _risk_level(disease):
    if disease in {"Pneumonia","COVID-19","Malaria","Dengue Fever","Typhoid"}: return "high"
    if disease in {"Flu","Hypertension","Diabetes","Anemia"}: return "medium"
    return "low"

def _get_advice(disease):
    advice = {
        "Flu":"Rest, stay hydrated, and consider OTC fever reducers. See a doctor if symptoms worsen after 7 days.",
        "Common Cold":"Drink warm fluids, rest, and use saline nasal spray. Usually resolves in 7–10 days.",
        "COVID-19":"Isolate immediately, monitor oxygen levels, and contact your healthcare provider. Seek emergency care if breathing is difficult.",
        "Pneumonia":"⚠️ Seek medical attention promptly. Often requires prescription antibiotics and possibly hospitalization.",
        "Dengue Fever":"⚠️ No specific antiviral — stay hydrated, monitor platelet counts. Seek immediate care if you notice bleeding.",
        "Typhoid":"⚠️ Requires prescription antibiotics. Practice strict hygiene to avoid spreading.",
        "Gastroenteritis":"Stay hydrated with ORS, eat bland foods, and rest. See a doctor if vomiting lasts more than 48 hours.",
        "Migraine":"Rest in a dark quiet room. OTC pain relievers may help. Consult a neurologist for recurring migraines.",
        "Anemia":"Increase iron/B12-rich foods. Consult a doctor for blood tests and targeted treatment.",
        "Hypertension":"⚠️ Monitor BP regularly. Reduce salt, exercise, and consult your doctor about medication.",
        "Diabetes":"Monitor blood sugar levels, follow a low-sugar diet, and consult your doctor for a management plan.",
        "Malaria":"⚠️ Requires immediate diagnosis and antimalarial medication. Do not delay seeking care.",
    }
    return advice.get(disease, "Please consult a qualified healthcare professional for diagnosis and treatment.")

if __name__ == "__main__":
    init_db()
    print("\n" + "="*50)
    print("  MedAssist Pro - Starting")
    print(f"  Chat: {'OpenAI GPT-4o-mini' if OPENAI_AVAILABLE else 'Rule-based (add OPENAI_API_KEY to .env)'}")
    print("  URL: http://localhost:5000")
    print("="*50 + "\n")
    app.run(debug=True)

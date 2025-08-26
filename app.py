# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import datetime
from dotenv import load_dotenv
import textwrap

# Optional OpenAI
load_dotenv()
USE_OPENAI = False
OPENAI_KEY = os.getenv("OPENAI_API_KEY")
if OPENAI_KEY:
    try:
        import openai
        openai.api_key = OPENAI_KEY
        USE_OPENAI = True
    except Exception:
        USE_OPENAI = False

# Paths
MODEL_PATH = "stress_model.pkl"
SCALER_PATH = "scaler.pkl"
LE_PATH = "label_encoder.pkl"
FEATURES_PATH = "feature_columns.pkl"
JOURNAL_DB = "journal_db.csv"
PRED_LOG = "prediction_log.csv"

# Ensure DB files
def ensure_csv(path, cols):
    if not os.path.exists(path):
        pd.DataFrame(columns=cols).to_csv(path, index=False)

ensure_csv(JOURNAL_DB, ["timestamp","mood_score","short_mood","journal","ai_reply"])
ensure_csv(PRED_LOG, ["timestamp","prediction"])

# Load model if exists
if not (os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH) and os.path.exists(LE_PATH) and os.path.exists(FEATURES_PATH)):
    st.warning("Model/artifact belum ditemukan. Jalankan train_model.py dulu sekali.")
else:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    le = joblib.load(LE_PATH)
    FEATURES = joblib.load(FEATURES_PATH)

# Helper: rule-based emotion detection
def simple_emotion_analysis(text):
    t = text.lower()
    score = 0
    if any(w in t for w in ["stres","stress","kewalahan","kacau","tertekan"]):
        score += 2
    if any(w in t for w in ["sedih","nangis","galau"]):
        score += 2
    if any(w in t for w in ["senang","lega","happy","bahagia"]):
        score -= 1
    return max(min(score,5),-2)

# AI reply (OpenAI if available, else rule-based)
def ai_reply(user_text, mood_score=5):
    if USE_OPENAI:
        try:
            messages = [
                {"role":"system","content":"You are a friendly empathetic student counselor. Reply in Indonesian concisely and supportively."},
                {"role":"user","content": user_text}
            ]
            resp = openai.ChatCompletion.create(model="gpt-4o-mini", messages=messages, max_tokens=250)
            return resp.choices[0].message.content.strip()
        except Exception as e:
            print("OpenAI error:", e)
            # fallback
    # fallback rule-based
    s = simple_emotion_analysis(user_text)
    if s>=3 or mood_score<=3:
        reply = ("Aku paham ini terasa berat. Coba tarik napas dalam-dalam beberapa kali. "
                 "Kalau mau, kita bisa atur rencana kecil: kerjakan 25 menit lalu istirahat 5 menit.")
    elif s>=1:
        reply = ("Kamu sedang berjuang, tapi sudah langkah bagus dengan bercerita. "
                 "Mungkin coba pecah tugas jadi bagian kecil supaya terasa lebih ringan.")
    else:
        reply = ("Kedengarannya cukup baik. Jangan lupa jaga pola tidur & hidrasi. "
                 "Kalau mau, aku bantu reminder kecil nanti.")
    if "deadline" in user_text.lower() or "tugas" in user_text.lower():
        reply += " PS: Istirahat juga produktif — istirahat singkat bisa bantu fokus kembali."
    return reply

# UI
st.set_page_config(page_title="Student Stress Companion", layout="wide")
st.title("💬 Student Stress Companion — AI Pendamping Stres Mahasiswa")
st.write("Journaling, check-in, dan dukungan praktis. Data tersimpan lokal.")

# Two-column layout: left main, right sidebar tools
left, right = st.columns([3,1])

with right:
    st.header("Quick Tools")
    st.write("Pomodoro sederhana")
    if "pomodoro" not in st.session_state:
        st.session_state.pomodoro = False
        st.session_state.timer = 25*60
    if st.button("Start Pomodoro"):
        st.session_state.pomodoro = True
        st.session_state.timer = 25*60
    if st.button("Stop Pomodoro"):
        st.session_state.pomodoro = False
    if st.session_state.pomodoro:
        if st.session_state.timer > 0:
            st.session_state.timer -= 5
        mins = st.session_state.timer // 60
        secs = st.session_state.timer % 60
        st.write(f"Remaining: {mins}:{secs:02d}")
    st.markdown("---")
    st.write("Privacy")
    st.write("- Data disimpan lokal (CSV).")
    if USE_OPENAI:
        st.success("OpenAI enabled for richer replies")
    else:
        st.info("OpenAI not configured. Using local replies.")

with left:
    tab1, tab2, tab3 = st.tabs(["Check-in", "Journaling / Curhat", "Timeline & Feed"])

    with tab1:
        st.header("Daily Check-in")
        mood = st.slider("Bagaimana mood/energi hari ini?", 0, 10, 6)
        short = st.selectbox("Pilih kata yang paling cocok", ["Senang","Biasa","Stres","Sedih","Cemas","Semangat"])
        note = st.text_area("Catatan singkat (opsional)", placeholder="Misal: tugas numpuk, kurang tidur, ada kabar baik...")
        if st.button("Simpan & Dapatkan Saran"):
            reply = ai_reply(note if note.strip()!="" else short, mood_score=mood)
            # simpan ke jurnal
            df = pd.read_csv(JOURNAL_DB)
            row = {
                "timestamp": datetime.datetime.now().isoformat(),
                "mood_score": mood,
                "short_mood": short,
                "journal": note,
                "ai_reply": reply
            }
            df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
            df.to_csv(JOURNAL_DB, index=False)
            st.success("Check-in tersimpan. Berikut saran:")
            st.write(reply)

    with tab2:
        st.header("Journaling & Curhat — ruang aman")
        journal_text = st.text_area("Tulis curhatan/jurnalmu di sini")
        tone = st.selectbox("Gaya balasan AI (opsional)", ["Empatik","Santai","Profesional"])
        anon = st.checkbox("Simpan anonim", value=True)
        if st.button("Kirim Curhat"):
            if not journal_text.strip():
                st.error("Tolong tulis sesuatu dulu.")
            else:
                reply = ai_reply(journal_text, mood_score=5)
                if tone == "Santai":
                    reply += "\n\nGaya santai: Santuy banget bro 😎"
                elif tone == "Profesional":
                    reply = ("Terima kasih sudah berbagi. Berikut beberapa strategi praktis:\n"
                             "- Pecah tugas kecil\n- Teknik relaksasi 5 menit\n- Pertimbangkan konsultasi ke layanan konseling kampus")
                # simpan
                df = pd.read_csv(JOURNAL_DB)
                row = {
                    "timestamp": datetime.datetime.now().isoformat(),
                    "mood_score": 5,
                    "short_mood": "curhat",
                    "journal": journal_text,
                    "ai_reply": reply
                }
                df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
                df.to_csv(JOURNAL_DB, index=False)
                st.success("Curhat tersimpan dan AI merespon:")
                st.write(reply)

                # OPTIONAL: Prediksi stress level if model available
                if os.path.exists(MODEL_PATH):
                    try:
                        # load needed (model already loaded above)
                        inp = {}
                        for f in joblib.load(FEATURES_PATH):
                            inp[f] = 5 if f!="blood_pressure" else 120
                        X = pd.DataFrame([inp])[joblib.load(FEATURES_PATH)]
                        Xs = joblib.load(SCALER_PATH).transform(X)
                        pred = joblib.load(MODEL_PATH).predict(Xs)
                        label = joblib.load(LE_PATH).inverse_transform(pred)[0]
                        st.info(f"Prediksi contoh (berdasarkan nilai netral): **{label}**")

                        # append to prediction log
                        pl = pd.read_csv(PRED_LOG)
                        pl = pd.concat([pl, pd.DataFrame([{
                            "timestamp": datetime.datetime.now().isoformat(),
                            "prediction": label
                        }])], ignore_index=True)
                        pl.to_csv(PRED_LOG, index=False)

                    except Exception as e:
                        st.warning(f"Prediksi model error: {e}")

    with tab3:
        st.header("Timeline & Support Feed")
        df = pd.read_csv(JOURNAL_DB)
        if df.empty:
            st.info("Belum ada jurnal / check-in. Mulai dari tab Check-in atau Curhat!")
        else:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df = df.sort_values("timestamp", ascending=False)
            for idx, row in df.head(20).iterrows():
                with st.expander(f"{row['short_mood']} — {row['timestamp']}"):
                    st.write(row['journal'] if pd.notna(row['journal']) and row['journal'].strip()!="" else "(tidak ada teks)")
                    st.markdown("**Balasan AI:**")
                    st.write(row['ai_reply'])

        st.markdown("---")
        st.subheader("Mood Chart (daily average)")
        if len(df)>0:
            daily = df.copy()
            daily['date'] = daily['timestamp'].dt.date
            daily_mean = daily.groupby('date').mood_score.mean().reset_index()
            daily_mean = daily_mean.set_index('date')
            st.line_chart(daily_mean)

st.caption("Prototype lokal — untuk produksi pindahkan storage ke DB dan amankan API keys.")

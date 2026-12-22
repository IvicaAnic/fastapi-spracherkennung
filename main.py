from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
import speech_recognition as sr
import io
import json
from datetime import datetime
from zoneinfo import ZoneInfo
from google import genai

app = FastAPI()

# Gemini Client initialisieren (liest GEMINI_API_KEY automatisch aus Render Environment)
client = genai.Client()

# Fahrplan beim Start einmalig in den Arbeitsspeicher laden
with open("fahrplan.json", "r", encoding="utf-8") as f:
    FAHRPLAN_DATA = json.load(f)

FAHRPLAN_TEXT = "\n".join([f"--- Seite {p['page']} ---\n{p['text']}" for p in FAHRPLAN_DATA])

# Deutsche Wochentage für präzise Fahrplan-Filterung
WOCHENTAGE = ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"]

@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/transcribe")
async def transcribe_and_answer(file: UploadFile = File(...)):
    audio_bytes = await file.read()
    recognizer = sr.Recognizer()
    
    with sr.AudioFile(io.BytesIO(audio_bytes)) as source:
        audio_data = recognizer.record(source)
        
    try:
        user_text = recognizer.recognize_google(audio_data, language="de-DE")
    except sr.UnknownValueError:
        return {"status": "error", "text": "Sprache nicht verstanden.", "answer": ""}
    except sr.RequestError as e:
        return {"status": "error", "text": f"API-Fehler: {e}", "answer": ""}

    # Aktuelle deutsche Zeit und Wochentag bestimmen
    jetzt = datetime.now(ZoneInfo("Europe/Berlin"))
    wochentag = WOCHENTAGE[jetzt.weekday()]
    heute_str = f"{wochentag}, {jetzt.strftime('%d.%m.%Y, %H:%M')} Uhr"
    
    prompt = f"""Du bist ein freundlicher Sprachassistent für den Abfahrtsplan am Stuttgart Hauptbahnhof.
Aktuelles Datum und Uhrzeit: {heute_str}.

Beantworte die Frage des Nutzers ausschließlich auf Basis des folgenden Abfahrtsplans.
Beachte dabei unbedingt:
1. Zwischenhalte (z.B. Heilbronn Hbf bei Zügen Richtung Würzburg oder Osterburken, oder Schwäbisch Hall-Hessental Richtung Crailsheim/Nürnberg).
2. Verkehrstage (Mo-Fr, Sa, So) und Gültigkeitszeiträume (*).
3. Formuliere die Antwort kurz, natürlich und perfekt zum Vorlesen (keine Sternchen, keine Aufzählungszeichen, keine Markdown-Formatierung).
4. Nenne die nächsten 2 bis 3 passenden Züge mit Abfahrtszeit, Zuglinie, Gleis und Ankunftszeit am Zielbahnhof.

Frage des Nutzers: "{user_text}"

Abfahrtsplan Stuttgart Hbf:
{FAHRPLAN_TEXT}
"""

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
        )
        answer_text = response.text
    except Exception as e:
        answer_text = f"Fehler bei der Fahrplansuche: {str(e)}"

    return {
        "status": "ok",
        "text": user_text,
        "answer": answer_text
    }

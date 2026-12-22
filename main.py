from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse, FileResponse
import speech_recognition as sr
import io
import json
import os
from datetime import datetime
from zoneinfo import ZoneInfo
from google import genai
from pydantic import BaseModel

app = FastAPI()

client = genai.Client()

with open("fahrplan.json", "r", encoding="utf-8") as f:
    FAHRPLAN_DATA = json.load(f)

FAHRPLAN_TEXT = "\n".join([f"--- Seite {p['page']} ---\n{p['text']}" for p in FAHRPLAN_DATA])

WOCHENTAGE = ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"]

class FahrplanAntwort(BaseModel):
    antwort_text: str
    seite: int

@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.get("/sbahn.pdf")
async def serve_pdf():
    if os.path.exists("sbahn.pdf"):
        return FileResponse("sbahn.pdf", media_type="application/pdf")
    return {"error": "sbahn.pdf nicht gefunden"}

@app.post("/transcribe")
async def transcribe_and_answer(file: UploadFile = File(...)):
    audio_bytes = await file.read()
    recognizer = sr.Recognizer()
    
    with sr.AudioFile(io.BytesIO(audio_bytes)) as source:
        audio_data = recognizer.record(source)
        
    try:
        user_text = recognizer.recognize_google(audio_data, language="de-DE")
    except sr.UnknownValueError:
        return {"status": "error", "text": "Sprache nicht verstanden. Bitte sprich etwas lauter und deutlicher.", "answer": "", "page": 1}
    except sr.RequestError as e:
        return {"status": "error", "text": f"API-Fehler: {e}", "answer": "", "page": 1}

    jetzt = datetime.now(ZoneInfo("Europe/Berlin"))
    wochentag = WOCHENTAGE[jetzt.weekday()]
    heute_str = f"{wochentag}, {jetzt.strftime('%d.%m.%Y, %H:%M')} Uhr"
    
    prompt = f"""Du bist ein freundlicher Sprachassistent für den Abfahrtsplan am Stuttgart Hauptbahnhof.
Aktuelles Datum und Uhrzeit: {heute_str}.

Beantworte die Frage des Nutzers ausschließlich auf Basis des folgenden Abfahrtsplans.
Beachte dabei unbedingt:
1. Zwischenhalte (z.B. Heilbronn Hbf bei Zügen Richtung Würzburg oder Osterburken, oder Schwäbisch Hall-Hessental Richtung Crailsheim/Nürnberg).
2. Verkehrstage (Mo-Fr, Sa, So) und Gültigkeitszeiträume (*).
3. Strukturiere 'antwort_text' sehr übersichtlich mit Absätzen (jeweils zwei Zeilenumbrüche \\n\\n zwischen den einzelnen Zügen), damit man jeden Zug sofort als eigenen Block erkennt:
   - Zeile 1: Kurzer Einleitungssatz (z.B. „Ab 9 Uhr gibt es folgende Verbindungen nach Heilbronn:“)
   - Danach für jeden der nächsten 3 Züge ein eigener Absatz im Format:
     „Verbindung 1: Abfahrt um 09:08 Uhr mit dem RE 8 von Gleis 7. Ankunft in Heilbronn Hbf um 09:47 Uhr.“
   - Verwende KEINE Markdown-Sternchen (*), Rauten (#) oder Sonderzeichen, damit die Sprachausgabe flüssig vorliest.
4. Gib in 'seite' die genaue Seitenzahl (als Zahl) an, auf der die erste passende Verbindung im Abfahrtsplan steht.

Frage des Nutzers: "{user_text}"

Abfahrtsplan Stuttgart Hbf:
{FAHRPLAN_TEXT}
"""

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_schema": FahrplanAntwort,
            },
        )
        ergebnis = json.loads(response.text)
        answer_text = ergebnis.get("antwort_text", "")
        page_num = ergebnis.get("seite", 1)
    except Exception as e:
        answer_text = f"Fehler bei der Fahrplansuche: {str(e)}"
        page_num = 1

    return {
        "status": "ok",
        "text": user_text,
        "answer": answer_text,
        "page": page_num
    }

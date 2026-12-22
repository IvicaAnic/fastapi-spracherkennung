from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse, FileResponse
import speech_recognition as sr
import io
import json
import os
import re
import time
from datetime import datetime
from zoneinfo import ZoneInfo
from google import genai
from pydantic import BaseModel

app = FastAPI()

client = genai.Client()

with open("fahrplan.json", "r", encoding="utf-8") as f:
    FAHRPLAN_DATA = json.load(f)

WOCHENTAGE = ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"]

class FahrplanAntwort(BaseModel):
    antwort_text: str
    seite: int

def filter_relevante_seiten(user_text: str, aktuelle_stunde: int) -> str:
    """Filtert nur die relevanten Seiten aus fahrplan.json, um das Token-Limit (250k TPM) zu schonen."""
    text_lower = user_text.lower()
    
    # 1. Gewünschte Uhrzeit aus der Frage erkennen (z.B. "ab 9 Uhr", "14:30", "um 18")
    gesuchte_stunde = aktuelle_stunde
    zeit_match = re.search(r'\b([01]?\d|2[0-3])\s*(?::\d{2}|\s*uhr)\b', text_lower)
    if zeit_match:
        gesuchte_stunde = int(zeit_match.group(1))
    elif "morgen" in text_lower and "heute morgen" not in text_lower:
        gesuchte_stunde = 8

    # Passende Stundenfenster definieren (gesuchte Stunde bis +3 Stunden)
    relevante_stunden = [(gesuchte_stunde + i) % 24 for i in range(4)]
    stunden_muster = [f"{h}:" for h in relevante_stunden]

    # 2. Zielort-Stichwörter aus der Frage extrahieren (Wörter > 3 Buchstaben ohne Füllwörter)
    stoppwoerter = {
        "wann", "fährt", "gibt", "einen", "eine", "nach", "heute", "morgen",
        "abend", "mittag", "bahn", "sbahn", "nächste", "nächster", "stuttgart",
        "hauptbahnhof", "bitte", "zeig", "welche", "züge", "kommt"
    }
    woerter = re.findall(r'[a-zäöüß]{4,}', text_lower)
    ziel_keywords = [w for w in woerter if w not in stoppwoerter]

    gefundene_seiten = []
    for p in FAHRPLAN_DATA:
        page_text = p["text"]
        page_lower = page_text.lower()
        
        zeit_passt = any(m in page_text for m in stunden_muster)
        ziel_passt = any(k in page_lower for k in ziel_keywords) if ziel_keywords else True
        
        if zeit_passt and ziel_passt:
            gefundene_seiten.append(f"--- Seite {p['page']} ---\n{page_text}")

    # Fallback: Falls zu wenig gefunden wurde, alle Seiten im Zeitfenster nehmen
    if len(gefundene_seiten) < 2:
        gefundene_seiten = [
            f"--- Seite {p['page']} ---\n{p['text']}"
            for p in FAHRPLAN_DATA
            if any(m in p["text"] for m in stunden_muster)
        ]

    # Maximal 18 Seiten (ca. 20.000 Tokens statt 200.000 Tokens) zurückgeben
    return "\n".join(gefundene_seiten[:18])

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
    
    # Nur die relevanten Fahrplan-Seiten vorfiltern (spart über 90% Tokens)
    relevanter_fahrplan = filter_relevante_seiten(user_text, jetzt.hour)
    
    prompt = f"""Du bist ein freundlicher Sprachassistent für den Abfahrtsplan am Stuttgart Hauptbahnhof.
Aktuelles Datum und Uhrzeit: {heute_str}.

Beantworte die Frage des Nutzers ausschließlich auf Basis des folgenden Auszugs aus dem Abfahrtsplan.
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

Relevanter Auszug aus dem Abfahrtsplan Stuttgart Hbf:
{relevanter_fahrplan}
"""

    for versuch in range(2):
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
            break
        except Exception as e:
            if "429" in str(e) and versuch == 0:
                time.sleep(5)
                continue
            answer_text = "Das kostenlose Anfrage-Limit der KI wurde kurzzeitig erreicht. Bitte warte 30 Sekunden und stelle deine Frage erneut."
            page_num = 1

    return {
        "status": "ok",
        "text": user_text,
        "answer": answer_text,
        "page": page_num
    }

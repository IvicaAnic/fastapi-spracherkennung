from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse, FileResponse
import speech_recognition as sr
import io
import json
import os
import re
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from google import genai
from google.genai import types
from pydantic import BaseModel

app = FastAPI()
client = genai.Client()

with open("fahrplan.json", "r", encoding="utf-8") as f:
    FAHRPLAN_DATA = json.load(f)

WOCHENTAGE = ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"]

class FahrplanAntwort(BaseModel):
    antwort_text: str
    seite: int

class TextAnfrage(BaseModel):
    frage: str

def bereinige_fahrplan_text(text: str) -> str:
    """Entfernt kryptische DB-Font-Sonderzeichen (Q, f, y, h, ô, õ), die die KI verwirren."""
    text = re.sub(r'\s+[Qfyhôõpürx]\b', '', text)
    text = re.sub(r'\be\s+(\d+)', r'S\1', text)
    return text

def ermittle_zielzeit_und_tag(user_text: str, jetzt: datetime) -> tuple[int, datetime, str]:
    """Ermittelt Zielstunde und Zieltag (heute vs. morgen) aus natürlicher Sprache."""
    text_lower = user_text.lower()
    ziel_datum = jetzt
    tag_hinweis = "heute"

    if re.search(r'\bmorgen\b', text_lower) and not re.search(r'\b(heute|guten)\s+morgen\b', text_lower):
        ziel_datum = jetzt + timedelta(days=1)
        tag_hinweis = "morgen"

    zeit_match = re.search(r'\b([01]?\d|2[0-3])\s*(?::\d{2}|\s*uhr)\b', text_lower)
    if zeit_match:
        gesuchte_stunde = int(zeit_match.group(1))
    elif any(w in text_lower for w in ["früh", "morgens", "vormittags"]):
        gesuchte_stunde = 7
    elif "mittags" in text_lower or "mittag" in text_lower:
        gesuchte_stunde = 12
    elif "nachmittags" in text_lower or "nachmittag" in text_lower:
        gesuchte_stunde = 15
    elif "abends" in text_lower or "abend" in text_lower:
        gesuchte_stunde = 19
    elif "nachts" in text_lower or "nacht" in text_lower:
        gesuchte_stunde = 23
    elif tag_hinweis == "morgen":
        gesuchte_stunde = 8
    else:
        gesuchte_stunde = jetzt.hour

    return gesuchte_stunde, ziel_datum, tag_hinweis

def filter_relevante_seiten(user_text: str, gesuchte_stunde: int) -> str:
    """Filtert relevante Seiten inkl. 1 Stunde Puffer davor und 3 Stunden danach."""
    text_lower = user_text.lower()

    # 1 Stunde vor der Zielstunde mitnehmen, falls ein Zug kurz vor der vollen Stunde fährt
    start_stunde = (gesuchte_stunde - 1) % 24
    relevante_stunden = [(start_stunde + i) % 24 for i in range(5)]
    stunden_muster = [f"\n{h}:" for h in relevante_stunden]

    stoppwoerter = {
        "wann", "fährt", "fahren", "gibt", "einen", "eine", "nach", "heute", "morgen",
        "morgens", "vormittags", "mittags", "mittag", "nachmittags", "nachmittag",
        "abends", "abend", "nachts", "nacht", "früh", "spät", "bahn", "sbahn",
        "nächste", "nächster", "nächsten", "stuttgart", "hauptbahnhof", "bitte",
        "zeig", "welche", "züge", "zug", "kommt", "verbindung", "verbindungen", "richtung"
    }
    woerter = re.findall(r'[a-zäöüß]{4,}', text_lower)
    ziel_keywords = [w for w in woerter if w not in stoppwoerter]

    gefundene_seiten = []
    for p in FAHRPLAN_DATA:
        page_text = bereinige_fahrplan_text(p["text"])
        page_lower = page_text.lower()

        zeit_passt = any(m in f"\n{page_text}" for m in stunden_muster)
        ziel_passt = any(k in page_lower for k in ziel_keywords) if ziel_keywords else True

        if zeit_passt and ziel_passt:
            gefundene_seiten.append(f"=== SEITE {p['page']} ===\n{page_text}")

    if len(gefundene_seiten) < 2:
        gefundene_seiten = [
            f"=== SEITE {p['page']} ===\n{bereinige_fahrplan_text(p['text'])}"
            for p in FAHRPLAN_DATA
            if any(m in f"\n{p['text']}" for m in stunden_muster)
        ]

    return "\n\n".join(gefundene_seiten[:20])

def suche_im_fahrplan(user_text: str) -> dict:
    jetzt = datetime.now(ZoneInfo("Europe/Berlin"))
    gesuchte_stunde, ziel_datum, tag_hinweis = ermittle_zielzeit_und_tag(user_text, jetzt)

    wochentag_heute = WOCHENTAGE[jetzt.weekday()]
    wochentag_ziel = WOCHENTAGE[ziel_datum.weekday()]
    heute_str = f"{wochentag_heute}, {jetzt.strftime('%d.%m.%Y, %H:%M')} Uhr"
    ziel_datum_str = f"{wochentag_ziel}, {ziel_datum.strftime('%d.%m.%Y')} (gewünschte Zeit: ab ca. {gesuchte_stunde}:00 Uhr)"

    relevanter_fahrplan = filter_relevante_seiten(user_text, gesuchte_stunde)

    prompt = f"""Du bist ein extrem präziser Fahrplan-Assistent für Stuttgart Hauptbahnhof.
Aktuelles Datum und Uhrzeit: {heute_str}.
Gewünschter Reisetag und Startzeitpunkt ({tag_hinweis}): {ziel_datum_str}.

STRENGE REGELN GEGEN FEHLER (BITTE EXAKT BEFOLGEN):
1. Nutze AUSSCHLIESSLICH Züge, Abfahrtszeiten, Ankunftszeiten, Zugnummern und Gleise, die WÖRTLICH im untenstehenden Auszug stehen.
2. ERFINDE NIEMALS eine Uhrzeit, eine Linie oder ein Gleis! Wenn ein Gleis im Text fehlt (z. B. während Baustellen/SEV), schreibe „Gleis nicht angegeben“.
3. Prüfe für jeden Zug die Verkehrstage (Mo-Fr, Sa, So) und Gültigkeitszeiträume (*) passend zum Reisetag ({wochentag_ziel}, {ziel_datum.strftime('%d.%m.%Y')}).
4. Suche die nächsten 3 passenden Züge ab ca. {gesuchte_stunde}:00 Uhr (wenn kurz vor {gesuchte_stunde}:00 Uhr ein Zug fährt, darfst du ihn als ersten Tipp nennen, solange die genaue Uhrzeit aus dem Plan stammt).
5. Formatiere 'antwort_text' ohne Sternchen (*) oder Rauten (#), mit zwei Zeilenumbrüchen (\n\n) zwischen den Verbindungen:
   - Einleitungssatz: „Am {wochentag_ziel} ab {gesuchte_stunde} Uhr gibt es folgende Verbindungen nach [Ziel]:“
   - Danach je Verbindung:
     „Verbindung 1: Abfahrt um [exakte Zeit] Uhr mit dem [exakter Zug, z.B. MEX 12 oder RE 6] von Gleis [exaktes Gleis]. Ankunft in [Ziel] um [exakte Ankunftszeit] Uhr.“
6. Setze 'seite' exakt auf die Zahl hinter „=== SEITE X ===“, auf der Verbindung 1 tatsächlich steht!

Frage des Nutzers: "{user_text}"

Auszug aus dem Abfahrtsplan Stuttgart Hbf:
{relevanter_fahrplan}
"""

    for versuch in range(2):
        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=FahrplanAntwort,
                ),
            )
            ergebnis = json.loads(response.text)
            answer_text = ergebnis.get("antwort_text", "")
            page_num = ergebnis.get("seite", 1)
            break
        except Exception as e:
            if "429" in str(e) and versuch == 0:
                time.sleep(5)
                continue
            answer_text = "Die Anfrage konnte aktuell nicht verarbeitet werden. Bitte versuche es in einigen Sekunden erneut."
            page_num = 1

    return {
        "status": "ok",
        "text": user_text,
        "answer": answer_text,
        "page": page_num
    }

@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.get("/sbahn.pdf")
async def serve_pdf():
    if os.path.exists("sbahn.pdf"):
        return FileResponse("sbahn.pdf", media_type="application/pdf")
    return {"error": "sbahn.pdf nicht gefunden"}

@app.post("/ask-text")
async def ask_text_endpoint(anfrage: TextAnfrage):
    if not anfrage.frage.strip():
        return {"status": "error", "text": "Bitte eine Frage eingeben.", "answer": "", "page": 1}
    return suche_im_fahrplan(anfrage.frage.strip())

@app.post("/transcribe")
async def transcribe_and_answer(file: UploadFile = File(...)):
    audio_bytes = await file.read()
    recognizer = sr.Recognizer()

    try:
        with sr.AudioFile(io.BytesIO(audio_bytes)) as source:
            audio_data = recognizer.record(source)
        user_text = recognizer.recognize_google(audio_data, language="de-DE")
    except sr.UnknownValueError:
        return {"status": "error", "text": "Sprache nicht verstanden. Bitte sprich etwas lauter und deutlicher.", "answer": "", "page": 1}
    except Exception as e:
        return {"status": "error", "text": f"Audio- oder API-Fehler: {e}", "answer": "", "page": 1}

    return suche_im_fahrplan(user_text)

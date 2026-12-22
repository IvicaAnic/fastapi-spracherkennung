from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
import speech_recognition as sr
import io

app = FastAPI()

@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/transcribe")
async def transcribe_audio(file: UploadFile = File(...)):
    audio_bytes = await file.read()
    recognizer = sr.Recognizer()
    
    # WAV-Daten aus dem Browser direkt im Arbeitsspeicher lesen
    with sr.AudioFile(io.BytesIO(audio_bytes)) as source:
        audio_data = recognizer.record(source)
        
    try:
        text = recognizer.recognize_google(audio_data, language="de-DE")
        return {"status": "ok", "text": text}
    except sr.UnknownValueError:
        return {"status": "error", "text": "Sprache nicht verstanden."}
    except sr.RequestError as e:
        return {"status": "error", "text": f"API-Fehler: {e}"}

import io
import time
import re
import torch
import torchaudio as ta
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, JSONResponse
from chatterbox import ChatterboxMultilingualTTS
from num2words import num2words
from datetime import datetime

app = FastAPI()

# -------------------------------
# Device Selection
# -------------------------------
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

print(f"Loading Multilingual TTS model on device: {device}")

# -------------------------------
# Detect Hindi or English
# -------------------------------
def detect_language(text: str) -> str:
    for ch in text:
        if "\u0900" <= ch <= "\u097F":
            return "hi"
    return "en"

# -------------------------------
# LOAD MODEL ONCE
# -------------------------------
tts_model = ChatterboxMultilingualTTS.from_pretrained(device=device)
AUDIO_PROMPT_PATH = "/media/vocab/e7c26124-50af-4761-94a7-61983de87073/siddika/Chatter_box/chatterbox-streaming/audio_prompt/train_hindifem_00002.wav"


# =====================================================================
#                ★ TEXT NORMALIZATION (ENGLISH SAFE) ★
# =====================================================================

# -----------------------------------------------------
# 1. Contractions
# -----------------------------------------------------
CONTRACTIONS = {
    r"\bI'm\b": "I am",
    r"\bI’m\b": "I am",
    r"\bI'd\b": "I would",
    r"\bI’d\b": "I would",
    r"\bcan't\b": "cannot",
    r"\bwon't\b": "will not",
    r"\bit's\b": "it is",
    r"\bdon't\b": "do not",
    r"\bdoesn't\b": "does not",
    r"\bthey're\b": "they are",
    r"\bwe're\b": "we are",
    r"\bthat's\b": "that is",
    r"\bthere's\b": "there is",
}

def expand_contractions(text):
    for c, e in CONTRACTIONS.items():
        text = re.sub(c, e, text, flags=re.IGNORECASE)
    return text


# -----------------------------------------------------
# 2. Date normalization
# -----------------------------------------------------
MONTHS = {
    1:"January",2:"February",3:"March",4:"April",5:"May",6:"June",
    7:"July",8:"August",9:"September",10:"October",11:"November",12:"December"
}

ORDINALS = {
    1:"first",2:"second",3:"third",4:"fourth",5:"fifth",6:"sixth",7:"seventh",8:"eighth",
    9:"ninth",10:"tenth",11:"eleventh",12:"twelfth",13:"thirteenth",14:"fourteenth",
    15:"fifteenth",16:"sixteenth",17:"seventeenth",18:"eighteenth",19:"nineteenth",
    20:"twentieth",21:"twenty first",22:"twenty second",23:"twenty third",24:"twenty fourth",
    25:"twenty fifth",26:"twenty sixth",27:"twenty seventh",28:"twenty eighth",29:"twenty ninth",
    30:"thirtieth",31:"thirty first"
}

def normalize_dates(text):

    # YYYY-MM-DD
    def iso_format(match):
        y, m, d = match.group(1), int(match.group(2)), int(match.group(3))
        return f"{ORDINALS[d]} {MONTHS[m]} {num2words(int(y)).replace('-', ' ')}"

    text = re.sub(r"(\d{4})-(\d{2})-(\d{2})", iso_format, text)

    # DD/MM/YYYY
    def slash_format(match):
        d, m, y = int(match.group(1)), int(match.group(2)), match.group(3)
        return f"{ORDINALS[d]} {MONTHS[m]} {num2words(int(y)).replace('-', ' ')}"

    text = re.sub(r"(\d{2})/(\d{2})/(\d{4})", slash_format, text)

    return text


# -----------------------------------------------------
# 3. Currency normalization
# -----------------------------------------------------
def normalize_currency(text):
    text = re.sub(r"₹(\d+)", lambda m: num2words(int(m.group(1))) + " rupees", text)
    text = re.sub(r"\$(\d+)", lambda m: num2words(int(m.group(1))) + " dollars", text)
    return text


# -----------------------------------------------------
# 4. Number normalization
# -----------------------------------------------------
def normalize_numbers(text):

    # Percentages
    def percent(match):
        return num2words(float(match.group(1))) + " percent"

    text = re.sub(r"(\d+(\.\d+)?)%", percent, text)

    # Decimals like 4.25
    def decimal(match):
        return num2words(float(match.group(1)))

    text = re.sub(r"\b(\d+\.\d+)\b", decimal, text)

    # Integers like 800
    def integer(match):
        return num2words(int(match.group())).replace("-", " ")

    text = re.sub(r"\b\d+\b", integer, text)

    return text


# -----------------------------------------------------
# 5. Clean punctuation (Hindi safe)
# -----------------------------------------------------
def clean_punctuation(text):
    text = text.replace("–", "-")
    text = re.sub(r"[^\w\s\.\,\%\$\₹/\-]", "", text)
    return text


# -----------------------------------------------------
# MASTER NORMALIZER (applies only for English)
# -----------------------------------------------------
def normalize_text(text: str, lang: str) -> str:

    if not text:
        return text

    # Only normalize English
    if lang == "hi":
        return text  # keep Hindi untouched

    original = text

    text = text.strip()
    text = clean_punctuation(text)
    text = expand_contractions(text)
    text = normalize_dates(text)
    text = normalize_currency(text)
    text = normalize_numbers(text)

    print("\n🔤 ORIGINAL:", original)
    print("🔤 NORMALIZED:", text, "\n")

    return text


# =====================================================================
#                          STREAMING API
# =====================================================================
@app.post("/synthesize")
async def synthesize_stream(request: Request):
    """
    Streams MP3 audio chunks for multilingual TTS with normalization (English only).
    """

    try:
        data = await request.json()
        text = data.get("text")

        if not text:
            return JSONResponse({"error": "Missing 'text' parameter"}, status_code=400)

        # language detection
        lang = detect_language(text)

        # apply normalization
        normalized_text = normalize_text(text, lang)

        print(f"\n==============================")
        print("🌐 Multilingual TTS Stream Start")
        print(f"Detected Language: {lang}")
        print(f"Input Text: {text}")
        print(f"Normalized: {normalized_text}")
        print("==============================\n")

        async def audio_stream():
            start_time = time.time()
            last_chunk_time = start_time
            total_audio_duration = 0
            chunk_count = 0

            try:
                for audio_chunk, metrics in tts_model.generate_stream(
                    text=normalized_text,
                    language_id=lang,
                    audio_prompt_path=AUDIO_PROMPT_PATH,
                    exaggeration=0.5,
                    temperature=0.8,
                    cfg_weight=0.5,
                    chunk_size=25  #changed from 25 to 50
                ):
                    chunk_start = time.time()

                    buf = io.BytesIO()
                    ta.save(buf, audio_chunk, tts_model.sr, format="mp3")
                    buf.seek(0)
                    chunk_bytes = buf.read()

                    chunk_count += 1
                    latency = chunk_start - last_chunk_time
                    total_audio_duration += audio_chunk.shape[-1] / tts_model.sr

                    print(f"🧩 Chunk {chunk_count} | Latency={latency:.3f}s")

                    last_chunk_time = chunk_start
                    yield chunk_bytes

                print("\n✅ Streaming Completed\n")

            except Exception as e:
                print("[Streaming Error]", e)
                yield b""

        return StreamingResponse(audio_stream(), media_type="audio/mpeg")

    except Exception as e:
        print("[API ERROR]", e)
        return JSONResponse({"error": str(e)}, status_code=500)


# -------------------------------
# Run server directly
# -------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5057)


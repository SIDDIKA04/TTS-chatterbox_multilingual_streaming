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
AUDIO_PROMPT_PATH = "/media/vocab/e7c26124-50af-4761-94a7-61983de87073/siddika/Chatter_box/chatterbox-streaming-copilot-extend-chatterbox-multilingual-tts/audio_prompt/train_hindifem_00002.wav"

# =====================================================================
#                      PCM CONVERSION (KEY CHANGE)
# =====================================================================
def audio_chunk_to_pcm_bytes(audio_chunk: torch.Tensor, sample_rate: int) -> bytes:
    """
    Convert a Chatterbox TTS chunk to 16-bit PCM (mono, little-endian) bytes.
    """
    if audio_chunk.ndim == 2:
        audio_chunk = audio_chunk.squeeze(0)

    audio_chunk = audio_chunk.cpu()

    # Float --> int16 PCM
    if audio_chunk.dtype.is_floating_point:
        audio_chunk = torch.clamp(audio_chunk, -1.0, 1.0)
        audio_chunk = (audio_chunk * 32767.0).to(torch.int16)
    else:
        audio_chunk = audio_chunk.to(torch.int16)

    return audio_chunk.numpy().tobytes()

# =====================================================================
#                ★ TEXT NORMALIZATION (ENGLISH ONLY) ★
# =====================================================================

# ----------------- Contractions -------------------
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

# ----------------- Date normalization -------------------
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

    def iso_format(match):
        y, m, d = match.group(1), int(match.group(2)), int(match.group(3))
        return f"{ORDINALS[d]} {MONTHS[m]} {num2words(int(y)).replace('-', ' ')}"

    text = re.sub(r"(\d{4})-(\d{2})-(\d{2})", iso_format, text)

    def slash_format(match):
        d, m, y = int(match.group(1)), int(match.group(2)), match.group(3)
        return f"{ORDINALS[d]} {MONTHS[m]} {num2words(int(y)).replace('-', ' ')}"

    text = re.sub(r"(\d{2})/(\d{2})/(\d{4})", slash_format, text)

    return text

# ----------------- Currency normalization -------------------
def normalize_currency(text):
    text = re.sub(r"₹(\d+)", lambda m: num2words(int(m.group(1))) + " rupees", text)
    text = re.sub(r"\$(\d+)", lambda m: num2words(int(m.group(1))) + " dollars", text)
    return text

# ----------------- Number normalization -------------------
def normalize_numbers(text):

    def percent(match):
        return num2words(float(match.group(1))) + " percent"

    text = re.sub(r"(\d+(\.\d+)?)%", percent, text)

    def decimal(match):
        return num2words(float(match.group(1)))

    text = re.sub(r"\b(\d+\.\d+)\b", decimal, text)

    def integer(match):
        return num2words(int(match.group())).replace("-", " ")

    text = re.sub(r"\b\d+\b", integer, text)

    return text

# ----------------- Punctuation cleanup -------------------
def clean_punctuation(text):
    text = text.replace("–", "-")
    text = re.sub(r"[^\w\s\.\,\%\$\₹/\-]", "", text)
    return text

# ----------------- Main normalizer -------------------
def normalize_text(text: str, lang: str) -> str:

    if not text:
        return text

    if lang == "hi":
        return text  # skip Hindi normalization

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
#                          STREAMING API (PCM)
# =====================================================================
@app.post("/synthesize")
async def synthesize_stream(request: Request):

    try:
        data = await request.json()
        text = data.get("text")

        if not text:
            return JSONResponse({"error": "Missing 'text' parameter"}, status_code=400)

        lang = detect_language(text)
        normalized_text = normalize_text(text, lang)

        print("\n==============================")
        print("🌐 Multilingual TTS Stream Start")
        print(f"Detected Language: {lang}")
        print(f"Input Text: {text}")
        print(f"Normalized: {normalized_text}")
        print("==============================\n")

        async def audio_stream():

            start_time = time.time()
            last_chunk_time = start_time
            chunk_count = 0

            try:
                for audio_chunk, metrics in tts_model.generate_stream(
                    text=normalized_text,
                    language_id=lang,
                    audio_prompt_path=AUDIO_PROMPT_PATH,
                    exaggeration=0.5,  #changed from 0.5 to 0.25
                    temperature=0.8,   #changed from 0.8 to 0.2
                    cfg_weight=0.5,    #changed from 0.5 to 1.3
                    chunk_size=25   # you can try 50 also
                ):
                    chunk_start = time.time()

                    # ⭐ Convert chunk to PCM bytes
                    chunk_bytes = audio_chunk_to_pcm_bytes(audio_chunk, tts_model.sr)

                    chunk_count += 1
                    latency = chunk_start - last_chunk_time
                    print(f"🧩 Chunk {chunk_count} | Latency={latency:.3f}s")

                    last_chunk_time = chunk_start
                    yield chunk_bytes  # ⭐ STREAM PCM

                print("\n✅ Streaming Completed\n")

            except Exception as e:
                print("[Streaming Error]", e)
                yield b""

        # ⭐ PCM STREAM MIME TYPE
        return StreamingResponse(audio_stream(), media_type="application/octet-stream")

    except Exception as e:
        print("[API ERROR]", e)
        return JSONResponse({"error": str(e)}, status_code=500)

# -------------------------------
# Run server directly
# -------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5057)


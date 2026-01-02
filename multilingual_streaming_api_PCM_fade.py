import io
import time
import re
import torch
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, JSONResponse
from chatterbox.mtl_tts import ChatterboxMultilingualTTS
from num2words import num2words
import logging
import warnings

warnings.filterwarnings("ignore")
logging.getLogger("chatterbox").setLevel(logging.ERROR)

app = FastAPI()

# ----------------------------------------------------
# DEVICE
# ----------------------------------------------------
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

print(f"[INFO] Loading multilingual TTS on {device}")

tts_model = ChatterboxMultilingualTTS.from_pretrained(device=device)
AUDIO_PROMPT_PATH = "/media/vocab/e7c26124-50af-4761-94a7-61983de87073/siddika/Chatter_box/chatterbox-streaming-copilot-extend-chatterbox-multilingual-tts/audio_prompt/train_hindifem_00002.wav"


# =====================================================================
#                ★ LANGUAGE DETECTION (ENGLISH / HINDI) ★
# =====================================================================
def detect_language(text):
    for ch in text:
        if "\u0900" <= ch <= "\u097F":
            return "hi"
    return "en"


# =====================================================================
#                ★ CHUNK SMOOTHING (REMOVES CLICKS) ★
# =====================================================================
def smooth_chunk(chunk, fade_samples=32):
    """
    Applies small fade-in/fade-out to eliminate click noise.
    chunk: torch.Tensor [1, N] or [N]
    """
    x = chunk.squeeze().cpu().numpy()

    N = len(x)
    if N < fade_samples * 2:
        return chunk  # skip tiny chunks

    fade = np.linspace(0, 1, fade_samples)

    # Fade-in
    x[:fade_samples] *= fade

    # Fade-out
    x[-fade_samples:] *= fade[::-1]

    return torch.from_numpy(x).unsqueeze(0)


# =====================================================================
#                  ★ PCM CONVERSION (16-bit) ★
# =====================================================================
def to_pcm_bytes(audio_chunk: torch.Tensor) -> bytes:
    if audio_chunk.ndim == 2:
        audio_chunk = audio_chunk.squeeze(0)

    audio_chunk = audio_chunk.cpu()
    audio_chunk = torch.clamp(audio_chunk, -1.0, 1.0)
    audio_chunk = (audio_chunk * 32767).to(torch.int16)
    return audio_chunk.numpy().tobytes()


# =====================================================================
#                  ★ TEXT NORMALIZATION (ENGLISH) ★
# =====================================================================

# Contractions
CONTRACTIONS = {
    r"\b([Ii])'?m\b": r"\1 am",
    r"\b([Ii])'?d\b": r"\1 would",
    r"\b([Ii])'?ll\b": r"\1 will",
    r"\b([Ii])'?ve\b": r"\1 have",

    r"\b([Yy])ou'?re\b": r"\1ou are",
    r"\b([Tt])hey'?re\b": r"\1hey are",
    r"\b([Ww])e'?re\b": r"\1e are",
    r"\b([Tt])hat'?s\b": r"\1hat is",
    r"\b([Tt])here'?s\b": r"\1here is",

    r"\b([Cc])an'?t\b": r"\1annot",
    r"\b([Ww])on'?t\b": r"\1ill not",
    r"\b([Dd])on'?t\b": r"\1o not",
    r"\b([Dd])oesn'?t\b": r"\1oes not",
}

def expand_contractions(text):
    for p, r in CONTRACTIONS.items():
        text = re.sub(p, r, text, flags=re.IGNORECASE)
    return text


# Date normalizer
MONTHS = {
    1:"January",2:"February",3:"March",4:"April",5:"May",6:"June",
    7:"July",8:"August",9:"September",10:"October",11:"November",12:"December"
}

ORDINALS = {
    1:"first",2:"second",3:"third",4:"fourth",5:"fifth",6:"sixth",7:"seventh",
    8:"eighth",9:"ninth",10:"tenth",11:"eleventh",12:"twelfth",13:"thirteenth",
    14:"fourteenth",15:"fifteenth",16:"sixteenth",17:"seventeenth",18:"eighteenth",
    19:"nineteenth",20:"twentieth",21:"twenty first",22:"twenty second",
    23:"twenty third",24:"twenty fourth",25:"twenty fifth",26:"twenty sixth",
    27:"twenty seventh",28:"twenty eighth",29:"twenty ninth",30:"thirtieth",
    31:"thirty first"
}

def normalize_dates(text):
    # YYYY-MM-DD
    def iso_fmt(m):
        y, mm, dd = m.group(1), int(m.group(2)), int(m.group(3))
        return f"{ORDINALS[dd]} {MONTHS[mm]} {num2words(int(y)).replace('-',' ')}"

    text = re.sub(r"(\d{4})-(\d{2})-(\d{2})", iso_fmt, text)

    # DD/MM/YYYY
    def slash_fmt(m):
        dd, mm, y = int(m.group(1)), int(m.group(2)), m.group(3)
        return f"{ORDINALS[dd]} {MONTHS[mm]} {num2words(int(y)).replace('-',' ')}"

    return re.sub(r"(\d{2})/(\d{2})/(\d{4})", slash_fmt, text)


def normalize_currency(text):
    text = re.sub(r"₹(\d+)", lambda m: num2words(int(m.group(1))) + " rupees", text)
    text = re.sub(r"\$(\d+)", lambda m: num2words(int(m.group(1))) + " dollars", text)
    return text


def normalize_numbers(text):

    text = re.sub(r"(\d+(\.\d+)?)%",
                  lambda m: num2words(float(m.group(1))) + " percent", text)

    text = re.sub(r"\b(\d+\.\d+)\b",
                  lambda m: num2words(float(m.group(1))), text)

    text = re.sub(r"\b\d+\b",
                  lambda m: num2words(int(m.group())).replace("-", " "), text)

    return text


def clean_punctuation(text):
    text = text.replace("’", "'").replace("‘", "'").replace("ʼ", "'")
    return re.sub(r"[^\w\s\.\,\%\$\₹/\-']", "", text)


def normalize_text(text, lang):
    if not text:
        return text

    # Hindi → no normalization (keeps pronunciation correct)
    if lang == "hi":
        return text

    text = text.strip()
    text = clean_punctuation(text)
    text = expand_contractions(text)
    text = normalize_dates(text)
    text = normalize_currency(text)
    text = normalize_numbers(text)

    return text


# =====================================================================
#                         ★ STREAMING TTS API ★
# =====================================================================
@app.post("/synthesize")
async def synthesize(request: Request):

    try:
        data = await request.json()
        text = data.get("text", "")

        if not text:
            return JSONResponse({"error": "Missing 'text'"}, status_code=400)

        lang = detect_language(text)
        norm_text = normalize_text(text, lang)

        print(f"\n===== STREAM START =====")
        print(f"Language: {lang}")
        print(f"Input: {text}")
        print(f"Normalized: {norm_text}")
        print("========================\n")

        async def stream_audio():

            last_t = time.time()
            count = 0

            for chunk, metrics in tts_model.generate_stream(
                text=norm_text,
                language_id=lang,
                audio_prompt_path=AUDIO_PROMPT_PATH,
                exaggeration=0.5,
                temperature=0.8,        # more stable
                cfg_weight=0.5,         # stronger prompt conditioning
                chunk_size=25           # smoother streaming
            ):
                count += 1
                now = time.time()

                # Smooth chunk → remove click pops
                chunk = smooth_chunk(chunk)

                pcm = to_pcm_bytes(chunk)

                print(f"Chunk {count} | Δt={now-last_t:.3f}s")
                last_t = now

                yield pcm

            print("===== STREAM END =====\n")

        return StreamingResponse(stream_audio(),
                                 media_type="application/octet-stream")

    except Exception as e:
        print("API ERROR:", e)
        return JSONResponse({"error": str(e)}, status_code=500)



if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5057)


import io
import time
import re
import torch
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, JSONResponse
from chatterbox.mtl_tts import ChatterboxMultilingualTTS
from num2words import num2words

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
AUDIO_PROMPT_PATH = (
    "/media/vocab/e7c26124-50af-4761-94a7-61983de87073/siddika/"
    "Chatter_box/chatterbox-streaming-copilot-extend-chatterbox-multilingual-tts/"
    "audio_prompt/train_hindifem_00002.wav"
)

# =====================================================================
# LANGUAGE DETECTION
# =====================================================================
def detect_language(text):
    for ch in text:
        if "\u0900" <= ch <= "\u097F":
            return "hi"
    return "en"


# =====================================================================
# CHUNK SMOOTHING
# =====================================================================
def smooth_chunk(chunk, fade_samples=32):
    x = chunk.squeeze().cpu().numpy()
    N = len(x)
    if N < fade_samples * 2:
        return chunk

    fade = np.linspace(0, 1, fade_samples)
    x[:fade_samples] *= fade
    x[-fade_samples:] *= fade[::-1]
    return torch.from_numpy(x).unsqueeze(0)


# =====================================================================
# PCM CONVERSION
# =====================================================================
def to_pcm_bytes(audio_chunk: torch.Tensor) -> bytes:
    if audio_chunk.ndim == 2:
        audio_chunk = audio_chunk.squeeze(0)
    audio_chunk = torch.clamp(audio_chunk, -1.0, 1.0)
    audio_chunk = (audio_chunk * 32767).to(torch.int16)
    return audio_chunk.cpu().numpy().tobytes()


# =====================================================================
# FULL NORMALIZER (Hindi + Indian-English)
# =====================================================================

# ----------------------------------------------------
# Indian English number converter (lakh/crore)
# ----------------------------------------------------
def num_to_indian_english(n: int) -> str:
    ones = ["", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
    teens = ["ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
             "sixteen", "seventeen", "eighteen", "nineteen"]
    tens = ["", "", "twenty", "thirty", "forty", "fifty",
            "sixty", "seventy", "eighty", "ninety"]

    def two_digit(num):
        if num < 10: return ones[num]
        if num < 20: return teens[num - 10]
        return tens[num // 10] + (" " + ones[num % 10] if num % 10 else "")

    def three_digit(num):
        if num < 100: return two_digit(num)
        return ones[num // 100] + " hundred" + (
            " " + two_digit(num % 100) if num % 100 else ""
        )

    parts = []
    crore = n // 10000000
    if crore:
        parts.append(two_digit(crore) + " crore")
        n %= 10000000

    lakh = n // 100000
    if lakh:
        parts.append(two_digit(lakh) + " lakh")
        n %= 100000

    thousand = n // 1000
    if thousand:
        parts.append(two_digit(thousand) + " thousand")
        n %= 1000

    if n > 0:
        parts.append(three_digit(n))

    return " ".join(parts).strip()


# ----------------------------------------------------
# English word pronunciation fixes
# ----------------------------------------------------
def fix_english_words(text: str) -> str:
    replacements = {
        r"\bcarat\b": "kerat",
        r"\bCarat\b": "Kerat",

        r"\bkerala\b": "Keh-reh-laa",
        r"\bKerala\b": "Keh-reh-laa",

        r"\bkarnataka\b": "Kar-na-ta-ka",
        r"\bKarnataka\b": "Kar-na-ta-ka",
    }
    for p, r in replacements.items():
        text = re.sub(p, r, text)
    return text


# ----------------------------------------------------
# FULL Hindi 0–99 mapping + fallback
# ----------------------------------------------------
HINDI_MAP = {
    0: "शून्य", 1: "एक", 2: "दो", 3: "तीन", 4: "चार", 5: "पाँच",
    6: "छह", 7: "सात", 8: "आठ", 9: "नौ", 10: "दस", 11: "ग्यारह",
    12: "बारह", 13: "तेरह", 14: "चौदह", 15: "पंद्रह", 16: "सोलह",
    17: "सत्रह", 18: "अठारह", 19: "उन्नीस", 20: "बीस", 21: "इक्कीस",
    22: "बाईस", 23: "तेईस", 24: "चौबीस", 25: "पच्चीस", 26: "छब्बीस",
    27: "सत्ताईस", 28: "अट्ठाईस", 29: "उनतीस", 30: "तीस", 31: "इकतीस",
    32: "बत्तीस", 33: "तैंतीस", 34: "चौंतीस", 35: "पैंतीस", 36: "छत्तीस",
    37: "सैंतीस", 38: "अड़तीस", 39: "उनतालीस", 40: "चालीस", 41: "इकतालीस",
    42: "बयालीस", 43: "तैंतालीस", 44: "चवालीस", 45: "पैंतालीस", 46: "छियालीस",
    47: "सैंतालीस", 48: "अड़तालीस", 49: "उनचास", 50: "पचास", 51: "इक्यावन",
    52: "बावन", 53: "तिरेपन", 54: "चौवन", 55: "पचपन", 56: "छप्पन",
    57: "सत्तावन", 58: "अट्ठावन", 59: "उनसाठ", 60: "साठ", 61: "इकसठ",
    62: "बासठ", 63: "तिरेसठ", 64: "चौंसठ", 65: "पैंसठ", 66: "छियासठ",
    67: "सड़सठ", 68: "अड़सठ", 69: "उनहत्तर", 70: "सत्तर", 71: "इकहत्तर",
    72: "बहत्तर", 73: "तिहत्तर", 74: "चौहत्तर", 75: "पचहत्तर", 76: "छिहत्तर",
    77: "सतहत्तर", 78: "अठहत्तर", 79: "उन्यासी", 80: "अस्सी", 81: "इक्यासी",
    82: "बयासी", 83: "तिरेासी", 84: "चौरासी", 85: "पचासी", 86: "छियासी",
    87: "सत्तासी", 88: "अट्ठासी", 89: "नवासी", 90: "नब्बे", 91: "इक्यानवे",
    92: "बानवे", 93: "तिरेानवे", 94: "चौरानवे", 95: "पचानवे", 96: "छियानवे",
    97: "सत्तानवे", 98: "अट्ठानवे", 99: "निन्यानवे"
}


def safe_num2words(num):
    if num <= 99:
        return HINDI_MAP[num]

    if num < 1000:
        h, r = divmod(num, 100)
        return HINDI_MAP[h] + " सौ" + (" " + safe_num2words(r) if r else "")

    if num < 100000:
        t, r = divmod(num, 1000)
        return safe_num2words(t) + " हज़ार" + (" " + safe_num2words(r) if r else "")

    if num < 10000000:
        l, r = divmod(num, 100000)
        return safe_num2words(l) + " लाख" + (" " + safe_num2words(r) if r else "")

    c, r = divmod(num, 10000000)
    return safe_num2words(c) + " करोड़" + (" " + safe_num2words(r) if r else "")


# ----------------------------------------------------
# MASTER NORMALIZER (used by API)
# ----------------------------------------------------
def normalize_text(text: str, lang: str):
    text = text.replace(",", "")

    if lang == "hi":
        text = re.sub(r"(₹|Rs\.?)\s*(\d+)",
                      lambda m: safe_num2words(int(m.group(2))) + " रुपये",
                      text)
        text = re.sub(r"\b\d+\b",
                      lambda m: safe_num2words(int(m.group())),
                      text)
        return text

    # ---------- English ----------
    text = re.sub(r"(₹|Rs\.?)\s*(\d+)",
                  lambda m: num_to_indian_english(int(m.group(2))) + " rupees",
                  text)

    text = re.sub(r"\b\d+\b",
                  lambda m: num_to_indian_english(int(m.group())),
                  text)

    text = fix_english_words(text)

    return re.sub(r"\s+", " ", text).strip()


# =====================================================================
# STREAMING API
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

        print("\n===== STREAM START =====")
        print("LANG:", lang)
        print("INPUT:", text)
        print("NORM :", norm_text)
        print("========================\n")

        async def stream_audio():
            last = time.time()
            count = 0

            for chunk, metrics in tts_model.generate_stream(
                text=norm_text,
                language_id=lang,
                audio_prompt_path=AUDIO_PROMPT_PATH,
                exaggeration=0.5,
                temperature=0.8,
                cfg_weight=0.5,
                chunk_size=25
            ):
                count += 1
                now = time.time()
                print(f"Chunk {count} | Δt={now-last:.3f}")
                last = now

                chunk = smooth_chunk(chunk)
                yield to_pcm_bytes(chunk)

            print("===== STREAM END =====")

        return StreamingResponse(stream_audio(),
                                 media_type="application/octet-stream")

    except Exception as e:
        print("ERROR:", e)
        return JSONResponse({"error": str(e)}, status_code=500)


# =====================================================================
# RUN SERVER
# =====================================================================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5060)


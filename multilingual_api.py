import io
import time
import traceback
import torch
import torchaudio as ta
from flask import Flask, request, Response, jsonify
from chatterbox.mtl_tts import ChatterboxMultilingualTTS

# -------------------------------------------------------
# Initialize Flask app
# -------------------------------------------------------
app = Flask(__name__)

# -------------------------------------------------------
# Device setup and model loading (global)
# -------------------------------------------------------
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

print(f"🔥 Using device: {device}")
tts_model = ChatterboxMultilingualTTS.from_pretrained(device=device)
print("✅ Chatterbox Multilingual TTS model loaded successfully!")

# -------------------------------------------------------
# Helpers
# -------------------------------------------------------
def detect_language(text: str) -> str:
    """Detect if text contains Devanagari (Hindi) or Latin (English)."""
    for ch in text:
        if "\u0900" <= ch <= "\u097F":
            return "hi"
    return "en"

def normalize_hindi_text(text: str) -> str:
    """Ensure proper Hindi punctuation and EOS handling."""
    text = text.replace("|", "।").replace(".", "।").strip()
    if not text.endswith("।"):
        text += "।"
    return text

# Optional speaker reference path
AUDIO_PROMPT_PATH = (
    "/media/vocab/e7c26124-50af-4761-94a7-61983de87073/siddika/Chatter_box/chatterbox-streaming/audio_prompt/train_hindifem_00002.wav"
)

# -------------------------------------------------------
# /synthesize endpoint (streaming MP3 chunks)
# -------------------------------------------------------
@app.route("/synthesize", methods=["POST"])
def synthesize_stream():
    try:
        data = request.get_json(force=True)
        text = data.get("text")
        # Auto language detection
        language_id = detect_language(text)

        if language_id == "hi":
            text = normalize_hindi_text(text)

        if not text:
            return jsonify({"error": "Missing 'text' parameter"}), 400
        if not language_id:
            return jsonify({"error": "Missing 'language_id' parameter"}), 400

        def audio_stream():
            """Generator function to stream audio chunks in real-time."""
            start_time = time.time()
            last_chunk_time = start_time
            total_audio_duration = 0.0
            chunk_count = 0

            print("\n🌍🚀 Starting MULTILINGUAL Chatterbox TTS streaming...")

            try:
                # Stream from model
                for audio_chunk, metrics in tts_model.generate_stream(
                    text=text,
                    language_id=language_id,
                    audio_prompt_path=AUDIO_PROMPT_PATH,
                    exaggeration=0.6,
                    cfg_weight=0.6,
                    temperature=0.8,
                    chunk_size=25,
                    context_window=50,
                    print_metrics=True,
                ):
                    chunk_start = time.time()

                    # Convert to MP3 bytes
                    buf = io.BytesIO()
                    ta.save(buf, audio_chunk, tts_model.sr, format="mp3")
                    buf.seek(0)
                    chunk_bytes = buf.read()

                    # Log chunk stats
                    chunk_count += 1
                    chunk_latency = chunk_start - last_chunk_time
                    total_elapsed = chunk_start - start_time
                    total_audio_duration += audio_chunk.shape[-1] / tts_model.sr

                    print(
                        f"🔹 Chunk {chunk_count} | "
                        f"Latency={chunk_latency:.3f}s | "
                        f"Elapsed={total_elapsed:.2f}s | "
                        f"Audio={total_audio_duration:.2f}s"
                    )

                    last_chunk_time = chunk_start
                    yield chunk_bytes

                # Summary
                total_time = time.time() - start_time
                rtf = total_time / total_audio_duration if total_audio_duration else 0
                print(
                    f"\n✅ Streaming Finished!\n"
                    f"Total Chunks: {chunk_count}\n"
                    f"Generation Time: {total_time:.3f}s\n"
                    f"Audio Duration: {total_audio_duration:.3f}s\n"
                    f"RTF: {rtf:.3f}\n"
                )

            except Exception as e:
                print("[TTS STREAM ERROR]", e)
                print(traceback.format_exc())
                yield b""

        # Return a streaming response with audio/mp3 type
        return Response(audio_stream(), mimetype="audio/mp3")

    except Exception as e:
        print("[TTS ERROR]", e)
        print(traceback.format_exc())
        return jsonify({"error": str(e)}), 500


# -------------------------------------------------------
# Health Check
# -------------------------------------------------------
@app.route("/", methods=["GET"])
def home():
    return jsonify({"status": "ok", "message": "Chatterbox Flask Streaming TTS is running 🚀"})


# -------------------------------------------------------
# Run Flask server
# -------------------------------------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5057, debug=True)


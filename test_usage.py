import torch
import torchaudio as ta
from chatterbox.mtl_tts import ChatterboxMultilingualTTS
import os

# ✅ Select device
device = "cuda" if torch.cuda.is_available() else "cpu"

# ✅ Load multilingual TTS model once
print("🔄 Loading multilingual TTS model...")
model = ChatterboxMultilingualTTS.from_pretrained(device=device)
print(f"✅ Model loaded on {device}")

# 🚫 Disable alignment analyzer for stability (English-style streaming)
#model.disable_alignment()
# 🔸 Optional: enable if you want to test pacing/alignment visualization
#model.enable_alignment()

# ✅ Speaker reference audio
AUDIO_PROMPT_PATH = (
    "/media/vocab/e7c26124-50af-4761-94a7-61983de87073/"
    "siddika/Chatter_box/chatterbox-streaming/audio_prompt/train_hindifem_00002.wav"
)

# ✅ 10 Hindi test sentences
hindi_texts = [
    "बगीचे में फूलों की खुशबू हवा में फैल रही थी।",
    "आज का दिन बहुत सुहावना है।",
    "सूरज की किरणें पेड़ों की पत्तियों से झलक रही हैं।",
    "बच्चे पार्क में खेल रहे हैं।",
    "मुझे चाय पीना बहुत पसंद है।",
    "यह किताब बहुत रोचक और जानकारीपूर्ण है।",
    "रात के आकाश में तारे चमक रहे थे।",
    "पक्षी सुबह-सुबह मधुर गीत गा रहे हैं।",
    "हम अगले हफ्ते यात्रा पर जाने की योजना बना रहे हैं।",
    "समय सबसे कीमती चीज़ है, इसे व्यर्थ मत जाने दो।"
]

# ✅ Output folder
os.makedirs("hindi_tts_outputs1", exist_ok=True)

# ✅ Loop through each text
for idx, text in enumerate(hindi_texts, start=1):
    print(f"\n🎙️ Generating audio for sentence {idx}: {text}")

    all_chunks = []
    try:
        # 🔹 Stream generation (yields audio chunks as they are produced)
        for audio_chunk, metrics in model.generate_stream(
            text=text,
            language_id="hi",
            audio_prompt_path=AUDIO_PROMPT_PATH,
            exaggeration=0.5,
            cfg_weight=0.5,
            temperature=0.8,
            repetition_penalty=2.0,
            min_p=0.05,
            top_p=1.0,
            chunk_size=25,
            context_window=50,
            fade_duration=0.02,
            print_metrics=True,
        ):
            all_chunks.append(audio_chunk)

        # Combine all streamed chunks
        if all_chunks:
            full_audio = torch.cat(all_chunks, dim=-1)

            # Save to disk
            output_path = f"hindi_tts_outputs1/output_{idx:02d}.wav"
            ta.save(output_path, full_audio, model.sr)
            print(f"✅ Saved: {output_path}")

            # Show metrics summary
            print(f"⏱️ Latency to first chunk: {metrics.latency_to_first_chunk:.3f}s")
            print(f"⚙️ RTF: {metrics.rtf:.3f}")
            print(f"🎧 Total duration: {metrics.total_audio_duration:.3f}s")
            print(f"🔹 Chunks: {metrics.chunk_count}")
        else:
            print(f"⚠️ No audio generated for sentence {idx}")

    except Exception as e:
        print(f"❌ Error while generating sentence {idx}: {e}")

print("\n🚀 All sentences processed successfully!")


import os
import sys
import requests

SERVER_URL = "http://localhost:5057/synthesize"

# Create output directory if it doesn’t exist
OUTPUT_DIR = "output_stream_hindi_new1"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def stream_tts(text: str, filename: str):
    """
    Streams TTS audio for the given text and saves as MP3.
    """
    output_path = os.path.join(OUTPUT_DIR, filename)
    headers = {"Content-Type": "application/json"}
    payload = {"text": text}

    print(f"\n🔹 Sending text to server: {text!r}")

    with requests.post(SERVER_URL, json=payload, stream=True) as response:
        if response.status_code != 200:
            print(f"❌ Error ({response.status_code}):", response.text)
            return

        print("🎙️ Receiving audio stream...")

        with open(output_path, "wb") as f:
            for i, chunk in enumerate(response.iter_content(chunk_size=4096)):
                if chunk:
                    f.write(chunk)
                    sys.stdout.write(f"\r🔊 Received chunk {i+1}")
                    sys.stdout.flush()

    print(f"\n✅ Saved: {output_path}")


if __name__ == "__main__":
    # Hindi sentences with EOS as "।"
    hindi_texts = [
        "आज सुबह जब मैं पार्क में टहलने गया तो मौसम बहुत सुहावना था।",
        "बगीचे में फूलों की खुशबू हवा में फैल रही थी।",
        "पास के पेड़ों पर पक्षी चहचहा रहे थे और सब कुछ बहुत शांत लग रहा था।",
        "मुझे लगा कि हर दिन की शुरुआत इसी सुकून के साथ होनी चाहिए।",
        "धीरे-धीरे सूरज की किरणें पेड़ों की पत्तियों पर पड़ रही थीं और रोशनी बिखेर रही थीं।",
        "हवा में हल्की ठंडक थी जो बहुत ताज़गी दे रही थी।",
        "मैंने गहरी सांस ली और खुद को बहुत हल्का महसूस किया।",
        "ऐसे पलों में जीवन का असली सौंदर्य महसूस होता है।",
        "प्रकृति के साथ समय बिताना हमेशा मन को शांति देता है।",
        "आज का दिन निश्चित रूप से बहुत सुंदर होने वाला है।",
    ]

    for idx, text in enumerate(hindi_texts, start=1):
        filename = f"hindi_tts_{idx:02d}.mp3"
        stream_tts(text, filename)


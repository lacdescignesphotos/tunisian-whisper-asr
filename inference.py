import sys
import torch
import soundfile as sf
import librosa
from transformers import WhisperProcessor, WhisperForConditionalGeneration, BitsAndBytesConfig
from peft import PeftModel

MODEL_BASE = "openai/whisper-medium"
ADAPTER_PATH = "./whisper-tunisian-final"

def transcribe(audio_path):
    processor = WhisperProcessor.from_pretrained(MODEL_BASE, language="Arabic", task="transcribe")
    bnb_config = BitsAndBytesConfig(load_in_8bit=True)
    base_model = WhisperForConditionalGeneration.from_pretrained(
        MODEL_BASE, quantization_config=bnb_config, use_kernels=False, device_map="auto"
    )
    model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
    model.eval()

    audio, sr = sf.read(audio_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)

    inputs = processor.feature_extractor(audio, sampling_rate=16000, return_tensors="pt").input_features.to("cuda", dtype=torch.float16)
    with torch.no_grad():
        predicted_ids = model.generate(inputs)

    return processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]

if __name__ == "__main__":
    fichier = sys.argv[1] if len(sys.argv) > 1 else "test.wav"
    print("Transcription :", transcribe(fichier))

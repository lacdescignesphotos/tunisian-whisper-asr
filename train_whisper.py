import io
import torch
import soundfile as sf
import librosa
from dataclasses import dataclass
from typing import Any, Dict, List, Union
from datasets import load_dataset, Dataset, Audio
from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    BitsAndBytesConfig,
)
from peft import prepare_model_for_kbit_training, LoraConfig, get_peft_model

MODEL_ID = "openai/whisper-medium"
LANGUAGE = "Arabic"
TASK = "transcribe"

processor = WhisperProcessor.from_pretrained(MODEL_ID, language=LANGUAGE, task=TASK)

@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": feature["labels"]} for feature in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch

print("Récupération de 1500 extraits tunisiens (LinTO)...")
stream = load_dataset("linagora/linto-dataset-audio-ar-tn", split="train", streaming=True)
stream = stream.cast_column("audio", Audio(decode=False))

echantillons = []
for item in stream:
    text_col = next((k for k in ["transcript", "transcription", "text", "sentence"] if k in item and item[k]), None)
    audio_info = item.get("audio")
    if text_col and audio_info and audio_info.get("bytes"):
        echantillons.append({
            "audio_bytes": audio_info["bytes"],
            "texte": str(item[text_col]).strip(),
        })
    if len(echantillons) >= 1500:
        break

dataset = Dataset.from_list(echantillons)
print(f"{len(dataset)} extraits récupérés. Préparation audio en 16 kHz...")

def prepare_batch(batch):
    array, sr = sf.read(io.BytesIO(batch["audio_bytes"]), dtype="float32")
    if array.ndim > 1:
        array = array.mean(axis=1)
    if sr != 16000:
        array = librosa.resample(array, orig_sr=sr, target_sr=16000)
    batch["input_features"] = processor.feature_extractor(
        array, sampling_rate=16000
    ).input_features[0]
    batch["labels"] = processor.tokenizer(batch["texte"]).input_ids
    return batch

dataset = dataset.map(prepare_batch, remove_columns=dataset.column_names)

bnb_config = BitsAndBytesConfig(load_in_8bit=True)

model = WhisperForConditionalGeneration.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    use_kernels=False,
    device_map="auto",
)
model = prepare_model_for_kbit_training(model)

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)

training_args = Seq2SeqTrainingArguments(
    output_dir="./whisper-tunisian-lora",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=1e-3,
    warmup_steps=30,
    max_steps=400,
    fp16=True,
    bf16=False,
    logging_steps=10,
    save_steps=100,
    remove_unused_columns=False,
    label_names=["labels"],
)

trainer = Seq2SeqTrainer(
    args=training_args,
    model=model,
    train_dataset=dataset,
    data_collator=data_collator,
    processing_class=processor.feature_extractor,
)

trainer.train()
model.save_pretrained("./whisper-tunisian-final")
processor.save_pretrained("./whisper-tunisian-final")
print("Entraînement terminé et sauvegardé dans ./whisper-tunisian-final")

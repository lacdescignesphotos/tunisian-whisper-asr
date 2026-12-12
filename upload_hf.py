from huggingface_hub import HfApi

api = HfApi()
api.upload_folder(
    folder_path="/home/quantum/ia-audio/whisper-finetune/whisper-tunisian-final",
    repo_id="lacdescignes/whisper-medium-tunisian-lora",
    repo_type="model",
    commit_message="Upload Whisper-Medium Tunisian LoRA adapter (Phase 1 - 1500 samples)"
)
print("Modèle publié avec succès sur Hugging Face : https://huggingface.co")

# Tunisian ASR — Fine-Tuning de Whisper-Medium (LoRA 8-bit)

Adaptation du modèle **OpenAI Whisper-Medium (768M paramètres)** à la reconnaissance vocale du **dialecte tunisien** et du **code-switching arabe/français**, entraîné intégralement en local sous Ubuntu avec des contraintes matérielles strictes (**8 Go de VRAM**).

## Objectifs et Défis Techniques
- **Adaptation linguistique** : Amélioration de la transcription de l'arabe tunisien parlé à partir de 1 500 échantillons du jeu de données `linagora/linto-dataset-audio-ar-tn`.
- **Optimisation mémoire (8 Go VRAM)** : Entraînement réalisé sur une **NVIDIA GTX 1070 (architecture Pascal)** grâce à la quantification **8-bit (`bitsandbytes`)** et aux adaptateurs **LoRA (`peft`)**, réduisant les paramètres entraînables à **0,61 %** (4,71M sur 768,5M paramètres) pour une empreinte VRAM maîtrisée de **3,6 Go**.
- **Pipeline audio autonome** : Décodage et rééchantillonnage direct en mémoire à 16 kHz via `soundfile` et `librosa` avec un `DataCollator` dédié au padding dynamique des séquences.

## Stack Technique
- **Modèle de base** : `openai/whisper-medium`
- **Méthode** : PEFT / LoRA (`r=16`, `lora_alpha=32`, cible `q_proj`, `v_proj`), FP16
- **Bibliothèques** : PyTorch (CUDA 12.6), Hugging Face Transformers, Datasets, BitsAndBytes, Gradio
- **Environnement** : Ubuntu Linux, AMD Ryzen 7 9700X, 32 Go DDR5, NVIDIA GTX 1070 8 Go

## Installation et Utilisation
```bash
git clone https://github.com/lacdescignesphotos/tunisian-whisper-asr.git
cd tunisian-whisper-asr
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

### Lancer une transcription en ligne de commande
```bash
python3 inference.py chemin/vers/audio.wav
```

### Lancer l'interface web de démonstration
```bash
python3 app.py
```

## Modèle Entraîné (Hugging Face)
Les poids de l'adaptateur LoRA sont hébergés sur Hugging Face :
- **Dépôt modèle :** [https://huggingface.co/lacdescignes/whisper-medium-tunisian-lora](https://huggingface.co/lacdescignes/whisper-medium-tunisian-lora)

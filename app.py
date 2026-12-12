import gradio as gr
from inference import transcribe

demo = gr.Interface(
    fn=transcribe,
    inputs=gr.Audio(type="filepath", label="Importer un audio (Arabe tunisien / Français)"),
    outputs=gr.Textbox(label="Transcription Whisper-Medium Fine-Tuné"),
    title="Tunisian ASR — Whisper-Medium Fine-Tuné (LoRA 8-bit)",
    description="Modèle OpenAI Whisper-Medium (768M) adapté au dialecte tunisien et au code-switching sur GPU 8 Go VRAM."
)

if __name__ == "__main__":
    demo.launch()

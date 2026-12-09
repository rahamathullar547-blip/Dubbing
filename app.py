import os
import subprocess
import tempfile
import asyncio
import gradio as gr
from groq import Groq
import edge_tts
import imageio_ffmpeg

FFMPEG_BIN = imageio_ffmpeg.get_ffmpeg_exe()

VOICES = {
    "English (US - Female)": "en-US-AriaNeural",
    "English (US - Male)": "en-US-GuyNeural",
    "Tamil (India - Female)": "ta-IN-PallaviNeural",
    "Tamil (India - Male)": "ta-IN-ValluvarNeural",
    "Hindi (India - Female)": "hi-IN-SwaraNeural",
    "Hindi (India - Male)": "hi-IN-MadhurNeural",
    "Spanish (Female)": "es-ES-ElviraNeural",
    "French (Female)": "fr-FR-DeniseNeural",
    "German (Female)": "de-DE-KatjaNeural",
    "Japanese (Female)": "ja-JP-NanamiNeural",
}

async def generate_tts(text, voice, output_path):
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(output_path)

def dub_video(video_path, target_lang_label, groq_api_key):
    if not video_path:
        raise gr.Error("Please upload a video file.")
    if not groq_api_key:
        groq_api_key = os.environ.get("GROQ_API_KEY", "")
    if not groq_api_key:
        raise gr.Error("Please enter your free Groq API Key.")

    client = Groq(api_key=groq_api_key)
    tmp_dir = tempfile.mkdtemp()
    extracted_audio = os.path.join(tmp_dir, "audio.mp3")
    dubbed_audio = os.path.join(tmp_dir, "dubbed.mp3")
    output_video = os.path.join(tmp_dir, "dubbed_output.mp4")

    # 1. Extract lightweight audio (16kHz mono MP3 to save bandwidth & RAM)
    subprocess.run([
        FFMPEG_BIN, "-y", "-i", video_path,
        "-vn", "-ac", "1", "-ar", "16000", "-b:a", "48k", extracted_audio
    ], check=True)

    # 2. Transcribe with Groq Whisper (Free & Fast)
    with open(extracted_audio, "rb") as file:
        transcription = client.audio.transcriptions.create(
            file=(extracted_audio, file.read()),
            model="whisper-large-v3-turbo",
            response_format="text"
        )

    # 3. Translate text using Groq Llama
    target_language = target_lang_label.split(" (")[0]
    chat = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "system",
                "content": f"Translate the following video transcript naturally into {target_language} for voiceover dubbing. Output ONLY the translated text without quotes or explanations."
            },
            {"role": "user", "content": transcription}
        ]
    )
    translated_text = chat.choices[0].message.content.strip()

    # 4. Generate Dubbed Voiceover with Edge-TTS (Free, Zero RAM)
    voice_id = VOICES[target_lang_label]
    asyncio.run(generate_tts(translated_text, voice_id, dubbed_audio))

    # 5. Merge audio into video WITHOUT re-encoding video (-c:v copy)
    subprocess.run([
        FFMPEG_BIN, "-y",
        "-i", video_path,
        "-i", dubbed_audio,
        "-c:v", "copy",
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-shortest",
        output_video
    ], check=True)

    return output_video, transcription, translated_text

with gr.Blocks(title="Lightweight AI Video Dubber") as demo:
    gr.Markdown("## 🎙️ Lightweight AI Video Dubber (Render Free Tier Ready)")
    gr.Markdown("Keep videos under **30 MB** to preserve your 5 GB monthly Render bandwidth.")
    
    with gr.Row():
        with gr.Column():
            video_input = gr.Video(label="Upload Video (MP4)")
            lang_dropdown = gr.Dropdown(
                choices=list(VOICES.keys()),
                value="Tamil (India - Female)",
                label="Target Dubbing Voice"
            )
            api_key_input = gr.Textbox(
                label="Groq API Key (Free at https://groq.com)",
                type="password",
                placeholder="gsk_..."
            )
            submit_btn = gr.Button("Dub Video", variant="primary")
        
        with gr.Column():
            video_output = gr.Video(label="Dubbed Video")
            orig_text = gr.Textbox(label="Original Transcript", lines=3)
            trans_text = gr.Textbox(label="Translated Script", lines=3)

    submit_btn.click(
        fn=dub_video,
        inputs=[video_input, lang_dropdown, api_key_input],
        outputs=[video_output, orig_text, trans_text]
    )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    demo.launch(server_name="0.0.0.0", server_port=port)

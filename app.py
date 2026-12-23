
import os
import uuid
import tempfile
import requests
import gradio as gr

HOHE_API_KEY = os.environ.get("HOHE_API_KEY")
HOHE_BASE_URL = "https://api.hohelabs.com/v1"


def hohe_translate(text, source, target):
    if not HOHE_API_KEY:
        raise ValueError("HOHE_API_KEY is not configured.")

    headers = {
        "Authorization": f"Bearer {HOHE_API_KEY}",
        "Content-Type": "application/json",
        "Idempotency-Key": str(uuid.uuid4())
    }

    response = requests.post(
        f"{HOHE_BASE_URL}/translate",
        headers=headers,
        json={
            "text": text,
            "source": source,
            "target": target
        },
        timeout=120
    )
    response.raise_for_status()
    return response.json()["text"]


def transcribe_amharic(audio_path):
    if not HOHE_API_KEY:
        raise ValueError("HOHE_API_KEY is not configured.")

    headers = {
        "Authorization": f"Bearer {HOHE_API_KEY}",
        "Idempotency-Key": str(uuid.uuid4())
    }

    with open(audio_path, "rb") as audio:
        response = requests.post(
            f"{HOHE_BASE_URL}/transcribe",
            headers=headers,
            files={
                "file": (os.path.basename(audio_path), audio)
            },
            data={"model": "hohe-asr"},
            timeout=180
        )

    response.raise_for_status()
    return response.json()["text"]


def hohe_tts(text):
    if not HOHE_API_KEY:
        raise ValueError("HOHE_API_KEY is not configured.")

    headers = {
        "Authorization": f"Bearer {HOHE_API_KEY}",
        "Content-Type": "application/json",
        "Idempotency-Key": str(uuid.uuid4())
    }

    response = requests.post(
        f"{HOHE_BASE_URL}/tts",
        headers=headers,
        json={"text": text},
        timeout=120
    )
    response.raise_for_status()

    with tempfile.NamedTemporaryFile(
        suffix=".wav", delete=False
    ) as f:
        f.write(response.content)
        return f.name


def make_audio(text):
    if not text or not text.strip():
        return None, "No text provided."

    try:
        return hohe_tts(text), "Audio generated successfully."
    except Exception as e:
        return None, f"Audio unavailable: {e}"


def speech_assistant(audio_path):
    if audio_path is None:
        return "", "", None, None, "Please upload or record audio."

    try:
        am = transcribe_amharic(audio_path)
        en = hohe_translate(am, "am", "en")
        am_audio, am_status = make_audio(am)

        status = (
            "Speech processing completed.\n"
            f"Amharic audio: {am_status}\n"
            "English audio: Not enabled (English TTS not verified)."
        )

        return am, en, am_audio, None, status

    except Exception as e:
        return "", "", None, None, f"Error: {e}"


def text_translation(text, direction):
    if not text or not text.strip():
        return "", "", None, None, "Please enter text."

    try:
        if direction == "Amharic → English":
            am = text
            en = hohe_translate(text, "am", "en")
        else:
            en = text
            am = hohe_translate(text, "en", "am")

        am_audio, am_status = make_audio(am)

        status = (
            "Translation completed.\n"
            f"Amharic audio: {am_status}\n"
            "English audio: Not enabled (English TTS not verified)."
        )

        return am, en, am_audio, None, status

    except Exception as e:
        return "", "", None, None, f"Error: {e}"


def generate_both_speeches(text, language):
    if not text or not text.strip():
        return "", "", None, None, "Please enter text."

    try:
        if language == "Amharic":
            am = text
            en = hohe_translate(text, "am", "en")
        else:
            en = text
            am = hohe_translate(text, "en", "am")

        am_audio, am_status = make_audio(am)

        status = (
            "Text processing completed.\n"
            f"Amharic audio: {am_status}\n"
            "English audio: Not enabled (English TTS not verified)."
        )

        return am, en, am_audio, None, status

    except Exception as e:
        return "", "", None, None, f"Error: {e}"


custom_css = """
.gradio-container {
    max-width: 1150px !important;
    margin: auto !important;
    background: #101214 !important;
}
body { background: #101214 !important; }
#hero {
    background: linear-gradient(145deg,#111418,#292e35,#424950);
    color: #f1f3f5;
    padding: 55px 30px;
    border-radius: 22px;
    text-align: center;
    border: 1px solid #69717a;
    margin-bottom: 20px;
}
#hero .book { font-size: 65px; margin-bottom: 15px; }
#hero h1 { font-size: 40px; font-weight: 800; color: #e4e8ec; }
#hero h2 { color: #b8c0c8; font-weight: 400; }
#hero p { color: #d0d5da; font-size: 16px; }
#credits {
    background: #20252b;
    color: #e5e9ed;
    padding: 25px;
    border-radius: 18px;
    text-align: center;
    border: 1px solid #59616a;
    margin-top: 18px;
}
#credits h2 { color: #d9dee4; }
#credits h3 { color: #f1f3f5; }
#credits p { color: #c4cbd2; }
#enter-button {
    background: linear-gradient(90deg,#555e68,#89939e);
    color: white;
    border: none;
    border-radius: 12px;
    font-weight: bold;
    margin-top: 20px;
}
"""


with gr.Blocks(
    title="Amharic AI Assistant ET",
    theme=gr.themes.Soft(
        primary_hue="slate",
        neutral_hue="slate"
    ),
    css=custom_css
) as final_app:

    with gr.Column(visible=True) as welcome_page:
        gr.HTML("""
        <div id="hero">
            <div class="book">📖</div>
            <h1>AMHARIC AI ASSISTANT ET</h1>
            <h2>Language Without Borders</h2>
            <p>Amharic and English Communication</p>
            <hr style="width:65%;border:0;border-top:1px solid #89939e;margin:28px auto;">
            <p>SPEECH RECOGNITION • TRANSLATION • TEXT TO SPEECH</p>
            <p>Connecting languages through Artificial Intelligence.</p>
        </div>
        """)

        gr.HTML("""
        <div id="credits">
            <h2>PROJECT INFORMATION</h2>
            <p><b>Developed by</b></p>
            <h3>Bereket Kefyalew</h3>
            <p><b>Academic Guidance</b></p>
            <h3>Professor Sikhar Kumar Sarma</h3>
            <hr style="border-color:#59616a;">
            <p>Gauhati University | Department of IT</p>
            <p>Powered by Hohe Labs</p>
            <p style="font-size:12px;color:#9da7b1;">AMHARIC AI ASSISTANT ET</p>
        </div>
        """)

        enter_btn = gr.Button(
            "ENTER APPLICATION →",
            variant="primary",
            size="lg",
            elem_id="enter-button"
        )

    with gr.Column(visible=False) as application_page:

        gr.Markdown("""
        # Amharic AI Assistant ET
        ### Translate, communicate and generate speech between Amharic and English.
        """)

        with gr.Tab("🎙️ Speech Assistant"):
            gr.Markdown("### Speak Amharic and receive text in both languages.")

            audio_input = gr.Audio(
                sources=["upload", "microphone"],
                type="filepath",
                label="Speak or upload Amharic audio"
            )
            speech_btn = gr.Button("Transcribe and Translate", variant="primary")
            amharic_output = gr.Textbox(label="Amharic Transcription", lines=4)
            english_output = gr.Textbox(label="English Translation", lines=4)
            speech_am_audio = gr.Audio(label="Amharic Audio")
            speech_en_audio = gr.Audio(label="English Audio")
            speech_status = gr.Textbox(label="Status", interactive=False)

            speech_btn.click(
                speech_assistant,
                inputs=audio_input,
                outputs=[
                    amharic_output, english_output,
                    speech_am_audio, speech_en_audio, speech_status
                ]
            )

        with gr.Tab("🌍 Translation"):
            gr.Markdown("### Translate in either direction and generate Amharic audio.")

            text_input = gr.Textbox(
                label="Enter your text",
                placeholder="Write in Amharic or English...",
                lines=5
            )
            direction = gr.Radio(
                choices=["Amharic → English", "English → Amharic"],
                value="Amharic → English",
                label="Translation direction"
            )
            translate_btn = gr.Button("Translate", variant="primary")
            translated_am = gr.Textbox(label="Amharic Text", lines=4)
            translated_en = gr.Textbox(label="English Text", lines=4)
            translated_am_audio = gr.Audio(label="Amharic Audio")
            translated_en_audio = gr.Audio(label="English Audio")
            translation_status = gr.Textbox(label="Status", interactive=False)

            translate_btn.click(
                text_translation,
                inputs=[text_input, direction],
                outputs=[
                    translated_am, translated_en,
                    translated_am_audio, translated_en_audio,
                    translation_status
                ]
            )

        with gr.Tab("🔊 Text to Speech"):
            gr.Markdown("### Enter Amharic or English text to generate speech.")

            tts_language = gr.Radio(
                choices=["Amharic", "English"],
                value="Amharic",
                label="Input language"
            )
            tts_input = gr.Textbox(
                label="Enter your text",
                placeholder="Type Amharic or English here...",
                lines=5
            )
            tts_btn = gr.Button("Generate Both Audio Versions", variant="primary")
            tts_am_text = gr.Textbox(label="Amharic Text", lines=3)
            tts_en_text = gr.Textbox(label="English Text", lines=3)
            tts_am_audio = gr.Audio(label="Amharic Speech")
            tts_en_audio = gr.Audio(label="English Speech")
            tts_status = gr.Textbox(label="Status", interactive=False)

            tts_btn.click(
                generate_both_speeches,
                inputs=[tts_input, tts_language],
                outputs=[
                    tts_am_text, tts_en_text,
                    tts_am_audio, tts_en_audio, tts_status
                ]
            )

        gr.Markdown("""
        ---
        <div style="text-align:center">
        **Amharic AI Assistant ET**

        Developed by **Bereket Kefyalew**

        Academic Guidance: **Professor Sikhar Kumar Sarma**

        Powered by **Hohe Labs**

        Gauhati University
        </div>
        """)

    enter_btn.click(
        lambda: (
            gr.update(visible=False),
            gr.update(visible=True)
        ),
        outputs=[welcome_page, application_page]
    )


if not HOHE_API_KEY:
    raise RuntimeError("Set HOHE_API_KEY in Render Environment Variables.")

final_app.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 10000))
)

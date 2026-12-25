
import os
import uuid
import tempfile
import requests
import gradio as gr

# ==========================================
# CONFIGURATION
# ==========================================

HOHE_API_KEY = os.environ.get("HOHE_API_KEY")
HOHE_BASE_URL = "https://api.hohelabs.com/v1"
TTS_API_KEY = os.environ.get("TTS_API_KEY")
TTS_BASE_URL = "https://api.tts.ai/v1"
TTS_ENGLISH_MODEL = "kokoro"
TTS_ENGLISH_VOICE = "af_bella"


# ==========================================
# HOHE LABS API
# ==========================================

def api_headers(json_content=False):
    if not HOHE_API_KEY:
        raise ValueError("HOHE_API_KEY is not configured in Render.")

    headers = {
        "Authorization": f"Bearer {HOHE_API_KEY}",
        "Idempotency-Key": str(uuid.uuid4())
    }

    if json_content:
        headers["Content-Type"] = "application/json"

    return headers


def hohe_translate(text, source, target):
    if not text or not text.strip():
        raise ValueError("Please enter some text.")

    response = requests.post(
        f"{HOHE_BASE_URL}/translate",
        headers=api_headers(True),
        json={
            "text": text.strip(),
            "source": source,
            "target": target
        },
        timeout=120
    )

    response.raise_for_status()
    return response.json()["text"]


def transcribe_amharic(audio_path):
    if not audio_path:
        raise ValueError("Please record or upload Amharic audio.")

    with open(audio_path, "rb") as audio:
        response = requests.post(
            f"{HOHE_BASE_URL}/transcribe",
            headers=api_headers(),
            files={
                "file": (os.path.basename(audio_path), audio)
            },
            data={"model": "hohe-asr"},
            timeout=180
        )

    response.raise_for_status()
    return response.json()["text"]


def hohe_tts(text):
    if not text or not text.strip():
        raise ValueError("No Amharic text to convert.")

    response = requests.post(
        f"{HOHE_BASE_URL}/tts",
        headers=api_headers(True),
        json={"text": text.strip()},
        timeout=120
    )

    response.raise_for_status()

    with tempfile.NamedTemporaryFile(
        suffix=".wav",
        delete=False
    ) as audio_file:
        audio_file.write(response.content)
        return audio_file.name


def english_tts(text):
    """Generate English MP3 audio with TTS.ai and return its local file path."""
    if not text or not text.strip():
        raise ValueError("No English text to convert.")
    if not TTS_API_KEY:
        raise ValueError("TTS_API_KEY is not configured in Render.")

    headers = {
        "Authorization": f"Bearer {TTS_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": TTS_ENGLISH_MODEL,
        "text": text.strip(),
        "voice": TTS_ENGLISH_VOICE,
        "language": "en",
        "format": "mp3"
    }
    response = requests.post(
        f"{TTS_BASE_URL}/tts/", headers=headers, json=payload, timeout=120
    )
    response.raise_for_status()

    content_type = response.headers.get("Content-Type", "").lower()
    if "audio/" in content_type or (
        response.content and not response.content.lstrip().startswith(b"{")
    ):
        audio_bytes = response.content
    else:
        try:
            job = response.json()
        except ValueError:
            raise RuntimeError("TTS.ai returned an unexpected response.")
        job_uuid = job.get("uuid")
        if not job_uuid:
            raise RuntimeError(job.get("error") or job.get("message") or
                               "TTS.ai did not return an audio job ID.")

        audio_bytes = None
        for _ in range(90):
            result_response = requests.get(
                f"{TTS_BASE_URL}/speech/results/",
                params={"uuid": job_uuid},
                headers={"Authorization": f"Bearer {TTS_API_KEY}"},
                timeout=30
            )
            result_response.raise_for_status()
            result = result_response.json()
            job_status = result.get("status", "").lower()
            if job_status == "completed":
                audio_url = result.get("result_url") or result.get("audio_url")
                if not audio_url:
                    raise RuntimeError("TTS.ai completed the job but returned no audio URL.")
                audio_response = requests.get(audio_url, timeout=60)
                audio_response.raise_for_status()
                audio_bytes = audio_response.content
                break
            if job_status in ("failed", "error"):
                raise RuntimeError(result.get("error") or "TTS.ai speech generation failed.")
            import time
            time.sleep(2)

        if audio_bytes is None:
            raise TimeoutError("TTS.ai took too long to generate English audio. Please try again.")

    if not audio_bytes:
        raise RuntimeError("TTS.ai returned an empty audio file.")
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as audio_file:
        audio_file.write(audio_bytes)
        return audio_file.name


# ==========================================
# AMHARIC SPEECH TO ENGLISH
# ==========================================

def amharic_speech_translation(audio_path):
    if audio_path is None:
        return "", "", None, "Please record or upload audio."

    try:
        amharic_text = transcribe_amharic(audio_path)
        english_text = hohe_translate(amharic_text, "am", "en")
        english_audio = english_tts(english_text)

        status = (
            "Translation completed successfully!\\n"
            "Amharic speech recognized.\\n"
            "English translation and English audio generated."
        )
        return amharic_text, english_text, english_audio, status

    except Exception as error:
        return "", "", None, f"Error: {error}"


# ==========================================
# ENGLISH SPEECH TO AMHARIC
# ==========================================

def english_speech_translation(english_text):
    if not english_text or not english_text.strip():
        return "", "", None, "No English speech was detected."

    try:
        amharic_text = hohe_translate(
            english_text, "en", "am"
        )

        amharic_audio = hohe_tts(amharic_text)

        status = (
            "English speech recognized by your browser.\n"
            "Amharic translation generated.\n"
            "Amharic audio generated."
        )

        return (
            english_text,
            amharic_text,
            amharic_audio,
            status
        )

    except Exception as error:
        return "", "", None, f"Error: {error}"


# ==========================================
# TEXT TRANSLATION
# ==========================================

def text_translation(text, direction):
    if not text or not text.strip():
        return "", "", None, None, "Please enter text."

    try:
        if direction == "Amharic → English":
            amharic_text = text.strip()
            english_text = hohe_translate(amharic_text, "am", "en")
        else:
            english_text = text.strip()
            amharic_text = hohe_translate(english_text, "en", "am")

        amharic_audio = hohe_tts(amharic_text)
        english_audio = english_tts(english_text)
        return (
            amharic_text,
            english_text,
            amharic_audio,
            english_audio,
            "Translation completed. Amharic and English audio generated successfully!"
        )
    except Exception as error:
        return "", "", None, None, f"Error: {error}"


# ==========================================
# TEXT TO SPEECH
# ==========================================

def amharic_text_to_speech(text):
    try:
        return hohe_tts(text), "Amharic audio generated successfully!"
    except Exception as error:
        return None, f"Error: {error}"


def english_text_to_speech(text):
    try:
        return english_tts(text), "English audio generated successfully!"
    except Exception as error:
        return None, f"Error: {error}"


# ==========================================
# ENGLISH BROWSER SPEECH RECOGNITION
# ==========================================

ENGLISH_RECOGNITION_JS = """
async (oldText) => {
    const SpeechRecognition =
        window.SpeechRecognition ||
        window.webkitSpeechRecognition;

    if (!SpeechRecognition) {
        alert(
            "English voice recognition is not supported " +
            "in this browser. Please use Google Chrome."
        );
        return [""];
    }

    return await new Promise((resolve) => {
        const recognition = new SpeechRecognition();

        recognition.lang = "en-US";
        recognition.continuous = false;
        recognition.interimResults = false;

        let transcript = "";

        recognition.onresult = (event) => {
            transcript = event.results[0][0].transcript;
        };

        let finished = false;
        const finish = () => {
            if (!finished) {
                finished = true;
                resolve([transcript]);
            }
        };

        recognition.onerror = (event) => {
            if (event.error !== "aborted" && event.error !== "no-speech") {
                alert(
                    "Microphone issue: " + event.error +
                    ". Check browser microphone permission and try again."
                );
            }
            finish();
        };

        recognition.onend = finish;

        try {
            recognition.start();
        } catch (error) {
            finish();
        }
    });
}
"""


# ==========================================
# CUSTOM DESIGN
# ==========================================

custom_css = """
.gradio-container {
    max-width: 1200px !important;
    margin: auto !important;
    background: #100b24 !important;
    color: white !important;
}

body {
    background: #100b24 !important;
}

#hero {
    background:
        radial-gradient(circle at 15% 15%, #a855f7 0%, transparent 38%),
        radial-gradient(circle at 85% 20%, #fb7185 0%, transparent 38%),
        linear-gradient(135deg, #30105d, #4c1d95, #9d174d, #f97316);
    color: white;
    padding: 65px 25px;
    border-radius: 25px;
    text-align: center;
    margin-bottom: 25px;
    border: 1px solid #d8b4fe;
    box-shadow: 0 12px 45px #9333ea44;
}

#hero .book {
    font-size: 65px;
}

#hero h1 {
    font-size: 38px;
    font-weight: 900;
    color: white;
}

#hero h2 {
    color: #ffe4f1;
    font-weight: 500;
}

#hero p {
    color: #fff1f5;
    font-size: 16px;
}

#credits {
    background: linear-gradient(135deg, #251044, #4a194f, #713047);
    color: white;
    padding: 28px;
    border-radius: 20px;
    text-align: center;
    border: 1px solid #c084fc;
    margin-top: 20px;
}

#credits h2, #credits h3 {
    color: white;
}

#credits p {
    color: #fce7f3;
}

#enter-button {
    background: linear-gradient(90deg, #9333ea, #ec4899, #f97316) !important;
    color: white !important;
    border: none !important;
    border-radius: 15px !important;
    font-weight: bold !important;
    margin-top: 20px;
}

button {
    border-radius: 12px !important;
}

.tab-nav button {
    font-weight: bold !important;
}

button.selected {
    border-color: #e879f9 !important;
}

textarea, input {
    border-radius: 12px !important;
}

footer {
    display: none !important;
}

.gr-panel, .gr-box {
    border-radius: 15px !important;
}

/* Responsive layout for phones and tablets */
@media (max-width: 768px) {
    .gradio-container {
        width: 100% !important;
        max-width: 100% !important;
        padding-left: 10px !important;
        padding-right: 10px !important;
    }

    #hero {
        padding: 34px 16px !important;
        border-radius: 18px !important;
        margin-bottom: 16px !important;
    }

    #hero .book {
        font-size: 48px !important;
    }

    #hero h1 {
        font-size: clamp(24px, 7vw, 32px) !important;
        line-height: 1.2 !important;
        overflow-wrap: anywhere;
    }

    #hero h2 {
        font-size: 21px !important;
    }

    #hero p {
        font-size: 14px !important;
        line-height: 1.5 !important;
    }

    #credits {
        padding: 20px 14px !important;
        border-radius: 16px !important;
        overflow-wrap: anywhere;
    }

    .tab-nav {
        display: flex !important;
        flex-wrap: wrap !important;
        gap: 5px !important;
        white-space: normal !important;
    }

    .tab-nav button {
        flex: 1 1 auto !important;
        min-width: 110px !important;
        font-size: 13px !important;
        padding: 9px 8px !important;
    }

    button {
        white-space: normal !important;
        min-height: 44px !important;
    }

    textarea, input {
        font-size: 16px !important;
    }

    .gr-panel, .gr-box {
        min-width: 0 !important;
        max-width: 100% !important;
    }
}

@media (max-width: 420px) {
    #hero h1 {
        font-size: 25px !important;
    }

    #credits h2 {
        font-size: 20px !important;
    }
}

@media (max-width: 768px) {
    html, body {
        width: 100% !important;
        max-width: 100% !important;
        overflow-x: hidden !important;
    }

    .gradio-container, .main, .wrap, .contain, .block,
    .form, .panel, .tabs, .tabitem {
        min-width: 0 !important;
        max-width: 100% !important;
        box-sizing: border-box !important;
    }

    .gradio-container {
        padding: 8px !important;
    }

    .gradio-container .row {
        flex-wrap: wrap !important;
        min-width: 0 !important;
    }

    .gradio-container .row > *,
    .gradio-container .column,
    .gradio-container textarea,
    .gradio-container input,
    .gradio-container audio {
        min-width: 0 !important;
        max-width: 100% !important;
        box-sizing: border-box !important;
    }

    .gradio-container audio {
        width: 100% !important;
    }

    .tab-nav {
        overflow-x: auto !important;
        flex-wrap: nowrap !important;
        max-width: 100% !important;
    }

    .tab-nav button {
        flex: 0 0 auto !important;
        min-width: max-content !important;
    }

    #hero, #credits {
        overflow-wrap: anywhere !important;
    }
}

"""


# ==========================================
# APPLICATION
# ==========================================

with gr.Blocks(
    title="Amharic AI Assistant ET by Bereket Kefyalew",
    theme=gr.themes.Soft(
        primary_hue="purple",
        secondary_hue="pink",
        neutral_hue="slate"
    ),
    css=custom_css
) as final_app:

    # WELCOME PAGE

    with gr.Column(visible=True) as welcome_page:

        gr.HTML("""
        <div id="hero">
            <div class="book">📖</div>

            <h1>AMHARIC AI ASSISTANT ET</h1>

            <h2>Language Without Borders</h2>

            <p>
                Translate, communicate and speak
                between Amharic and English.
            </p>

            <hr style="
                width:65%;
                border:0;
                border-top:1px solid #fbcfe8;
                margin:28px auto;
            ">

            <p>
                🎙️ SPEECH RECOGNITION
                &nbsp; • &nbsp;
                🌍 TRANSLATION
                &nbsp; • &nbsp;
                🔊 TEXT TO SPEECH
            </p>

            <p>
                Connecting languages through Artificial Intelligence.
            </p>

            <p><b>Developed by Bereket Kefyalew</b></p>
        </div>
        """)

        gr.HTML("""
        <div id="credits">
            <h2>PROJECT INFORMATION</h2>

            <p><b>Developed by</b></p>
            <h3>Bereket Kefyalew</h3>

            <p><b>Academic Guidance</b></p>
            <h3>Professor Sikhar Kumar Sarma</h3>

            <hr style="border-color:#c084fc;">

            <p>Gauhati University | Department of IT</p>
            <p>Powered by Hohe Labs &amp; TTS.ai</p>

            <p style="font-size:12px;">
                AMHARIC AI ASSISTANT ET
            </p>
        </div>
        """)

        enter_btn = gr.Button(
            "ENTER APPLICATION →",
            variant="primary",
            size="lg",
            elem_id="enter-button"
        )

    # MAIN APPLICATION

    with gr.Column(visible=False) as application_page:

        gr.Markdown("""
        # 🌍 Amharic AI Assistant ET

        ### Your bridge between Amharic and English.
        """)

        with gr.Tabs():

            # ----------------------------------
            # SPEECH TRANSLATION
            # ----------------------------------

            with gr.Tab("🎙️ Speech Translator"):

                gr.Markdown(
                    "### Amharic speech → English translation"
                )

                am_audio_input = gr.Audio(
                    sources=["upload", "microphone"],
                    type="filepath",
                    label="Record or upload Amharic speech"
                )

                am_speech_btn = gr.Button(
                    "Translate Amharic Speech",
                    variant="primary"
                )

                am_speech_text = gr.Textbox(
                    label="Amharic transcription",
                    lines=3
                )

                am_speech_english = gr.Textbox(
                    label="English translation",
                    lines=3
                )

                am_speech_audio = gr.Audio(
                    label="Generated English audio"
                )

                am_speech_status = gr.Textbox(
                    label="Status",
                    interactive=False
                )

                am_speech_btn.click(
                    amharic_speech_translation,
                    inputs=am_audio_input,
                    outputs=[
                        am_speech_text,
                        am_speech_english,
                        am_speech_audio,
                        am_speech_status
                    ]
                )

                gr.Markdown("---")

                gr.Markdown(
                    "### English speech → Amharic translation"
                )

                english_hidden = gr.Textbox(
                    visible=False,
                    label="English speech transcript"
                )

                english_speech_btn = gr.Button(
                    "🎤 Speak English",
                    variant="primary"
                )

                gr.Markdown(
                    "On phones, allow microphone access when your browser asks. "
                    "If voice recording is unavailable, use the Text Translation tab."
                )

                english_speech_text = gr.Textbox(
                    label="English transcription",
                    lines=3
                )

                english_speech_amharic = gr.Textbox(
                    label="Amharic translation",
                    lines=3
                )

                english_speech_audio = gr.Audio(
                    label="Amharic audio"
                )

                english_speech_status = gr.Textbox(
                    label="Status",
                    interactive=False
                )

                english_speech_btn.click(
                    english_speech_translation,
                    inputs=english_hidden,
                    outputs=[
                        english_speech_text,
                        english_speech_amharic,
                        english_speech_audio,
                        english_speech_status
                    ],
                    js=ENGLISH_RECOGNITION_JS
                )

            # ----------------------------------
            # TEXT TRANSLATION
            # ----------------------------------

            with gr.Tab("🌍 Text Translation"):

                gr.Markdown(
                    "### Translate Amharic and English in both directions."
                )

                text_input = gr.Textbox(
                    label="Enter your text",
                    placeholder="Write Amharic or English here...",
                    lines=5
                )

                direction = gr.Radio(
                    choices=[
                        "Amharic → English",
                        "English → Amharic"
                    ],
                    value="Amharic → English",
                    label="Translation direction"
                )

                translate_btn = gr.Button(
                    "Translate Text",
                    variant="primary"
                )

                translated_am = gr.Textbox(
                    label="Amharic",
                    lines=4
                )

                translated_en = gr.Textbox(
                    label="English",
                    lines=4
                )

                translated_am_audio = gr.Audio(
                    label="Generated Amharic audio"
                )

                translated_en_audio = gr.Audio(
                    label="Generated English audio"
                )

                translation_status = gr.Textbox(
                    label="Status",
                    interactive=False
                )

                translate_btn.click(
                    text_translation,
                    inputs=[text_input, direction],
                    outputs=[
                        translated_am,
                        translated_en,
                        translated_am_audio,
                        translated_en_audio,
                        translation_status
                    ]
                )

            # ----------------------------------
            # TEXT TO SPEECH
            # ----------------------------------

            with gr.Tab("🔊 Text to Speech"):

                gr.Markdown(
                    "### Generate spoken audio from text."
                )

                tts_input = gr.Textbox(
                    label="Enter Amharic text",
                    placeholder="Type Amharic here...",
                    lines=5
                )

                tts_btn = gr.Button(
                    "Generate Amharic Speech",
                    variant="primary"
                )

                tts_audio = gr.Audio(
                    label="Generated Amharic speech"
                )

                tts_status = gr.Textbox(
                    label="Status",
                    interactive=False
                )

                tts_btn.click(
                    amharic_text_to_speech,
                    inputs=tts_input,
                    outputs=[tts_audio, tts_status]
                )

                gr.Markdown("---")

                gr.Markdown("### English text to speech (TTS.ai)")

                english_tts_input = gr.Textbox(
                    label="Enter English text",
                    placeholder="Type English here...",
                    lines=4
                )

                english_tts_btn = gr.Button(
                    "Generate English Speech",
                    variant="primary"
                )

                english_tts_audio = gr.Audio(
                    label="Generated English speech"
                )

                english_tts_status = gr.Textbox(
                    label="Status",
                    interactive=False
                )

                english_tts_btn.click(
                    english_text_to_speech,
                    inputs=english_tts_input,
                    outputs=[english_tts_audio, english_tts_status]
                )

        gr.Markdown("""
        ---

        <div style="text-align:center">

        **Amharic AI Assistant ET**

        Developed by **Bereket Kefyalew**

        Academic Guidance: **Professor Sikhar Kumar Sarma**

        Gauhati University | Department of IT

        Powered by **Hohe Labs & TTS.ai**

        </div>
        """)

    # WELCOME PAGE NAVIGATION

    enter_btn.click(
        lambda: (
            gr.update(visible=False),
            gr.update(visible=True)
        ),
        outputs=[welcome_page, application_page]
    )


# ==========================================
# START SERVER
# ==========================================

if not HOHE_API_KEY:
    raise RuntimeError(
        "Set HOHE_API_KEY in Render Environment Variables."
    )

final_app.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 10000))
)

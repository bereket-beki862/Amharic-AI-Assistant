import os
import uuid
import tempfile
import time
import requests
import gradio as gr

# ============================================================
# CONFIGURATION
# ============================================================
HOHE_API_KEY = os.environ.get("HOHE_API_KEY")
HOHE_BASE_URL = "https://api.hohelabs.com/v1"
TTS_API_KEY = os.environ.get("TTS_API_KEY")
TTS_BASE_URL = "https://api.tts.ai/v1"
TTS_ENGLISH_MODEL = "kokoro"
TTS_ENGLISH_VOICE = "af_bella"
APP_DIR = os.path.dirname(os.path.abspath(__file__))
WELCOME_PHOTO = os.path.join(APP_DIR, "welcome_photo.webp")


# ============================================================
# HOHE LABS: AMHARIC TRANSCRIPTION, TRANSLATION AND TTS
# ============================================================
def api_headers(json_content=False):
    if not HOHE_API_KEY:
        raise ValueError("HOHE_API_KEY is not configured in Render.")
    headers = {
        "Authorization": f"Bearer {HOHE_API_KEY}",
        "Idempotency-Key": str(uuid.uuid4()),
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
        json={"text": text.strip(), "source": source, "target": target},
        timeout=120,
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
            files={"file": (os.path.basename(audio_path), audio)},
            data={"model": "hohe-asr"},
            timeout=180,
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
        timeout=120,
    )
    response.raise_for_status()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as audio_file:
        audio_file.write(response.content)
        return audio_file.name


# ============================================================
# TTS.AI: ENGLISH TEXT TO SPEECH
# ============================================================
def english_tts(text):
    if not text or not text.strip():
        raise ValueError("No English text to convert.")
    if not TTS_API_KEY:
        raise ValueError("TTS_API_KEY is not configured in Render.")

    headers = {
        "Authorization": f"Bearer {TTS_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": TTS_ENGLISH_MODEL,
        "text": text.strip(),
        "voice": TTS_ENGLISH_VOICE,
        "language": "en",
        "format": "mp3",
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
        except ValueError as exc:
            raise RuntimeError("TTS.ai returned an unexpected response.") from exc
        job_uuid = job.get("uuid")
        if not job_uuid:
            raise RuntimeError(
                job.get("error") or job.get("message") or
                "TTS.ai did not return an audio job ID."
            )
        audio_bytes = None
        for _ in range(90):
            result_response = requests.get(
                f"{TTS_BASE_URL}/speech/results/",
                params={"uuid": job_uuid},
                headers={"Authorization": f"Bearer {TTS_API_KEY}"},
                timeout=30,
            )
            result_response.raise_for_status()
            result = result_response.json()
            job_status = result.get("status", "").lower()
            if job_status == "completed":
                audio_url = result.get("result_url") or result.get("audio_url")
                if not audio_url:
                    raise RuntimeError(
                        "TTS.ai completed the job but returned no audio URL."
                    )
                audio_response = requests.get(audio_url, timeout=60)
                audio_response.raise_for_status()
                audio_bytes = audio_response.content
                break
            if job_status in ("failed", "error"):
                raise RuntimeError(
                    result.get("error") or "TTS.ai speech generation failed."
                )
            time.sleep(2)
        if audio_bytes is None:
            raise TimeoutError(
                "TTS.ai took too long to generate English audio. Please try again."
            )

    if not audio_bytes:
        raise RuntimeError("TTS.ai returned an empty audio file.")
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as audio_file:
        audio_file.write(audio_bytes)
        return audio_file.name


# ============================================================
# APP FUNCTIONS
# ============================================================
def amharic_speech_translation(audio_path):
    if not audio_path:
        return "", "", None
    try:
        amharic_text = transcribe_amharic(audio_path)
        english_text = hohe_translate(amharic_text, "am", "en")
        english_audio = english_tts(english_text)
        return amharic_text, english_text, english_audio
    except Exception as error:
        raise gr.Error(f"Translation failed: {error}")


def text_translation(text, direction):
    if not text or not text.strip():
        raise gr.Error("Please enter some text first.")
    try:
        if direction == "Amharic → English":
            amharic_text = text.strip()
            english_text = hohe_translate(amharic_text, "am", "en")
        else:
            english_text = text.strip()
            amharic_text = hohe_translate(english_text, "en", "am")
        amharic_audio = hohe_tts(amharic_text)
        english_audio = english_tts(english_text)
        return amharic_text, english_text, amharic_audio, english_audio
    except Exception as error:
        raise gr.Error(f"Translation failed: {error}")


def amharic_text_to_speech(text):
    if not text or not text.strip():
        raise gr.Error("Please enter Amharic text first.")
    try:
        return hohe_tts(text)
    except Exception as error:
        raise gr.Error(f"Amharic audio generation failed: {error}")


def english_text_to_speech(text):
    if not text or not text.strip():
        raise gr.Error("Please enter English text first.")
    try:
        return english_tts(text)
    except Exception as error:
        raise gr.Error(f"English audio generation failed: {error}")


# ============================================================
# DESIGN: WELCOME, COLOURFUL PILL TABS, MOBILE RESPONSIVE
# ============================================================
custom_css = """
:root { color-scheme: dark; }
html, body { width:100%; max-width:100%; overflow-x:hidden !important; }
body { background:#100b24 !important; }
.gradio-container {
    width:100% !important; max-width:1180px !important; margin:auto !important;
    padding:18px !important; background:#100b24 !important; color:#fff !important;
}
#hero {
    text-align:center; padding:34px 24px 30px; border-radius:26px;
    background:radial-gradient(circle at 12% 5%,#8b5cf6 0,transparent 38%),
      radial-gradient(circle at 90% 15%,#ec4899 0,transparent 35%),
      linear-gradient(135deg,#211044,#35105e 55%,#571747);
    border:1px solid #c084fc; box-shadow:0 16px 45px #0005;
}
#hero h1 { color:#fff; font-size:clamp(25px,4vw,40px); line-height:1.12;
    white-space:nowrap; margin:4px 0 8px; font-weight:900; }
#hero .tagline { color:#f5d0fe; font-size:17px; margin:0; }
#welcome-photo { max-width:430px !important; margin:20px auto 12px !important; }
#photo-caption { text-align:center; margin:10px 0 18px; }
#photo-caption h2 { color:white; font-size:25px; margin:7px 0; }
#photo-caption p { color:#f5d0fe; font-size:17px; margin:4px 0; }
#credits {
    text-align:center; padding:22px 18px; border-radius:20px; margin-top:18px;
    background:linear-gradient(135deg,#251044,#4a194f,#713047);
    border:1px solid #c084fc;
}
#credits h3 { color:white; margin:5px 0 12px; }
#credits p { color:#fce7f3; margin:7px 0; }
#continue-button {
    background:linear-gradient(90deg,#7c3aed,#db2777,#ea580c) !important;
    border:0 !important; border-radius:999px !important; color:white !important;
    font-weight:800 !important; min-height:54px !important; font-size:18px !important;
    max-width:360px; margin:20px auto 0 !important;
}
#app-heading { text-align:center; margin:6px 0 18px; }
#app-heading h1 { color:#fff; font-size:clamp(22px,4vw,34px); line-height:1.15;
    white-space:nowrap; margin:0 0 7px; }
#app-heading p { color:#e9d5ff; margin:0; font-size:15px; }
.tab-nav { display:flex !important; flex-wrap:wrap !important; gap:10px !important;
    justify-content:center !important; border:0 !important; margin:12px 0 20px !important; }
.tab-nav button {
    border:1px solid #ffffff30 !important; border-radius:999px !important;
    padding:12px 19px !important; font-weight:800 !important; color:white !important;
    background:#27213d !important; transition:transform .18s ease,filter .18s ease;
}
.tab-nav button:nth-child(1) { background:linear-gradient(120deg,#7c3aed,#9333ea) !important; }
.tab-nav button:nth-child(2) { background:linear-gradient(120deg,#0e7490,#0891b2) !important; }
.tab-nav button:nth-child(3) { background:linear-gradient(120deg,#be185d,#e11d48) !important; }
.tab-nav button.selected { outline:3px solid #ffffff70 !important; filter:brightness(1.15);
    box-shadow:0 5px 20px #0005 !important; }
.tab-nav button:hover { transform:translateY(-2px); filter:brightness(1.12); }
button { border-radius:14px !important; font-weight:700 !important; }
textarea, input { border-radius:13px !important; }
textarea { font-size:19px !important; line-height:1.55 !important; }
input { font-size:17px !important; }
.gr-panel, .gr-box, .block { border-radius:16px !important; }
.gradio-container audio { width:100% !important; max-width:100% !important; }
footer { display:none !important; }
@media (max-width:768px) {
  .gradio-container { padding:9px !important; }
  #hero { padding:24px 13px !important; border-radius:19px !important; }
  #hero h1 { font-size:clamp(21px,6vw,30px) !important; white-space:normal !important; }
  #hero .tagline { font-size:15px !important; }
  #welcome-photo { max-width:100% !important; width:100% !important; }
  #photo-caption h2 { font-size:21px !important; }
  #photo-caption p { font-size:15px !important; }
  #credits { padding:18px 12px !important; }
  #app-heading h1 { font-size:clamp(20px,5.7vw,29px) !important; white-space:normal !important; }
  .tab-nav { display:grid !important; grid-template-columns:repeat(3,minmax(0,1fr)) !important;
      gap:6px !important; }
  .tab-nav button { min-width:0 !important; width:100% !important; padding:10px 5px !important;
      font-size:12px !important; line-height:1.2 !important; white-space:normal !important; }
  .gradio-container .row { flex-wrap:wrap !important; }
  .gradio-container .row > *, .gradio-container .column, .block,
  textarea, input, audio { min-width:0 !important; max-width:100% !important;
      box-sizing:border-box !important; }
  textarea { font-size:18px !important; }
  button { min-height:45px !important; white-space:normal !important; }
}
@media (max-width:380px) {
  .tab-nav button { font-size:11px !important; padding:9px 3px !important; }
}
"""


# ============================================================
# GRADIO APPLICATION
# ============================================================
with gr.Blocks(
    title="Amharic AI Assistant ET | Bereket Kefyalew",
    theme=gr.themes.Soft(
        primary_hue="purple", secondary_hue="pink", neutral_hue="slate"
    ),
    css=custom_css,
) as final_app:
    with gr.Column(visible=True) as welcome_page:
        gr.HTML("""
        <section id="hero">
          <h1>🌍 AMHARIC AI ASSISTANT ET</h1>
          <p class="tagline">Your bridge between Amharic and English.</p>
        </section>
        """)
        if os.path.exists(WELCOME_PHOTO):
            gr.Image(
                value=WELCOME_PHOTO, label=None, show_label=False,
                interactive=False, container=True, elem_id="welcome-photo"
            )
        else:
            gr.Markdown(
                "**Welcome photo not found.** Add `welcome_photo.webp` beside `app.py` in GitHub."
            )
        gr.HTML("""
        <div id="photo-caption">
          <h2>Bereket Kefyalew</h2>
          <p>with Professor Sikhar Kumar Sarma</p>
        </div>
        <div id="credits">
          <h3>PROJECT INFORMATION</h3>
          <p><b>Developed by</b></p>
          <h3>Bereket Kefyalew</h3>
          <p><b>Academic Guidance</b></p>
          <h3>Professor Sikhar Kumar Sarma</h3>
          <hr style="border-color:#c084fc; margin:20px auto;">
          <p>Gauhati University | Department of IT</p>
          <p>Powered by Hohe Labs &amp; TTS.ai</p>
          <p style="font-size:12px; letter-spacing:1px;">AMHARIC AI ASSISTANT ET</p>
        </div>
        """)
        continue_btn = gr.Button(
            "Continue →", variant="primary", size="lg", elem_id="continue-button"
        )

    with gr.Column(visible=False) as application_page:
        gr.HTML("""
        <div id="app-heading">
          <h1>🌍 Amharic AI Assistant ET</h1>
          <p>Produced by Bereket Kefyalew</p>
        </div>
        """)

        with gr.Tabs():
            with gr.Tab("🎙️ Speech Translator"):
                gr.Markdown("### Amharic speech → English translation")
                am_audio_input = gr.Audio(
                    sources=["upload", "microphone"], type="filepath",
                    label="Record or upload Amharic speech"
                )
                am_speech_btn = gr.Button(
                    "Translate Amharic Speech", variant="primary"
                )
                am_speech_text = gr.Textbox(
                    label="Amharic transcription", lines=3, text_align="left"
                )
                am_speech_english = gr.Textbox(
                    label="English translation", lines=3, text_align="left"
                )
                am_speech_audio = gr.Audio(label="Generated English audio")
                am_speech_btn.click(
                    amharic_speech_translation,
                    inputs=am_audio_input,
                    outputs=[am_speech_text, am_speech_english, am_speech_audio],
                )

            with gr.Tab("🌐 Text Translation"):
                gr.Markdown("### Translate between Amharic and English")
                text_input = gr.Textbox(
                    label="Enter your text",
                    placeholder="Write Amharic or English here...", lines=5,
                )
                direction = gr.Radio(
                    choices=["Amharic → English", "English → Amharic"],
                    value="Amharic → English", label="Translation direction",
                )
                translate_btn = gr.Button("Translate Text", variant="primary")
                translated_am = gr.Textbox(label="Amharic", lines=4)
                translated_en = gr.Textbox(label="English", lines=4)
                translated_am_audio = gr.Audio(label="Generated Amharic audio")
                translated_en_audio = gr.Audio(label="Generated English audio")
                translate_btn.click(
                    text_translation,
                    inputs=[text_input, direction],
                    outputs=[
                        translated_am, translated_en,
                        translated_am_audio, translated_en_audio,
                    ],
                )

            with gr.Tab("🔊 Text to Speech"):
                gr.Markdown("### Generate audio from typed text")
                gr.Markdown("#### Amharic text to speech")
                tts_input = gr.Textbox(
                    label="Enter Amharic text", placeholder="Type Amharic here...",
                    lines=4,
                )
                tts_btn = gr.Button("Generate Amharic Speech", variant="primary")
                tts_audio = gr.Audio(label="Generated Amharic speech")
                tts_btn.click(amharic_text_to_speech, inputs=tts_input, outputs=tts_audio)

                gr.Markdown("---")
                gr.Markdown("#### English text to speech")
                english_tts_input = gr.Textbox(
                    label="Enter English text", placeholder="Type English here...",
                    lines=4,
                )
                english_tts_btn = gr.Button(
                    "Generate English Speech", variant="primary"
                )
                english_tts_audio = gr.Audio(label="Generated English speech")
                english_tts_btn.click(
                    english_text_to_speech,
                    inputs=english_tts_input,
                    outputs=english_tts_audio,
                )

        gr.Markdown("""
        ---
        <div style="text-align:center; line-height:1.9;">
          **Amharic AI Assistant ET**<br>
          Produced by **Bereket Kefyalew**<br>
          Academic Guidance: **Professor Sikhar Kumar Sarma**<br>
          Gauhati University | Department of IT<br>
          Powered by **Hohe Labs &amp; TTS.ai**
        </div>
        """)

    continue_btn.click(
        lambda: (gr.update(visible=False), gr.update(visible=True)),
        outputs=[welcome_page, application_page],
    )

if not HOHE_API_KEY:
    raise RuntimeError("Set HOHE_API_KEY in Render Environment Variables.")

final_app.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 10000)),
)

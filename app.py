
import os
import re
import json
import subprocess
import tempfile
from pathlib import Path
from io import BytesIO
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# =========================================================
# CONFIGURATION
# =========================================================

APP_NAME = os.getenv("APP_NAME", "VoxAI")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()

MODEL_SIZE = "small"  # Faster default; medium and large-v3 remain selectable.
DEVICE_SETTING = os.getenv("DEVICE", "auto").lower()
COMPUTE_TYPE_SETTING = os.getenv("COMPUTE_TYPE", "int8")

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "500"))
MAX_DURATION_SECONDS = 2 * 60 * 60

HF_TOKEN = os.getenv("HF_TOKEN", "").strip()

# Default AI output language. Change this value to "tamil" or "english"
# if you want a different default; the sidebar selector can also override it.
DEFAULT_OUTPUT_LANGUAGE = "thanglish"

LANGUAGE_OPTIONS = {
    "Thanglish (Default)": "thanglish",
    "Tamil": "tamil",
    "English": "english",
}

WHISPER_LANGUAGES = {
    "Auto Detect": None,
    "Thanglish (Tamil + English mixed)": "thanglish",
    "Tamil": "ta",
    "English": "en",
    "Hindi": "hi",
    "Malayalam": "ml",
    "Telugu": "te",
    "Kannada": "kn",
    "French": "fr",
    "German": "de",
    "Spanish": "es",
    "Japanese": "ja",
    "Chinese": "zh",
}

AUDIO_EXTENSIONS = ["mp3", "wav", "m4a", "ogg", "flac", "aac"]
VIDEO_EXTENSIONS = ["mp4", "mkv", "mov", "webm", "avi", "m4v"]

st.set_page_config(
    page_title=APP_NAME,
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# PROFESSIONAL THEME
# =========================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: linear-gradient(135deg, #08111f 0%, #101a2e 55%, #101827 100%);
        color: #edf2ff;
    }

    [data-testid="stSidebar"] {
        background: #0b1424;
        border-right: 1px solid #263650;
    }

    .hero {
        padding: 30px;
        border-radius: 20px;
        background: linear-gradient(120deg, #152b4c, #243d68, #342d64);
        border: 1px solid #405b86;
        margin-bottom: 25px;
    }

    .hero h1 {
        font-size: 38px;
        font-weight: 800;
        margin-bottom: 8px;
        color: white;
    }

    .hero p {
        color: #d5e3ff;
        font-size: 15px;
    }

    .section-card {
        background: #121f33;
        border: 1px solid #2a3c59;
        border-radius: 15px;
        padding: 20px;
        margin-bottom: 16px;
    }

    .speaker {
        background: #172a43;
        border-left: 4px solid #6c9fff;
        border-radius: 9px;
        padding: 12px;
        margin: 8px 0;
    }

    .small-muted {
        color: #a8bad5;
        font-size: 13px;
    }

    div.stButton > button {
        background: linear-gradient(90deg, #356de6, #7455d8);
        color: white;
        border: none;
        border-radius: 9px;
        font-weight: 600;
        min-height: 42px;
    }

    div.stButton > button:hover {
        border: 1px solid #a9c4ff;
        color: white;
    }

    [data-testid="stMetric"] {
        background: #14243a;
        padding: 14px;
        border: 1px solid #304766;
        border-radius: 12px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)

# =========================================================
# SESSION STATE
# =========================================================

DEFAULT_STATE = {
    "transcript": "",
    "original_transcript": "",
    "segments": [],
    "report": "",
    "source_name": "",
    "detected_language": "",
    "duration": 0,
    "chat_history": [],
    "diarization_status": "",
}

for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# UTILITIES
# =========================================================

def format_time(seconds):
    seconds = max(0, int(seconds))
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60

    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"

    return f"{minutes:02d}:{secs:02d}"


def run_command(command, timeout=1800):
    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )

    if result.returncode != 0:
        raise RuntimeError(
            result.stderr[-3000:] or "Command execution failed."
        )

    return result.stdout


def get_media_duration(file_path):
    output = run_command(
        [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(file_path),
        ],
        timeout=120,
    )

    try:
        return float(output.strip())
    except ValueError:
        return 0.0


def extract_audio(input_path, output_path):
    run_command(
        [
            "ffmpeg",
            "-y",
            "-i", str(input_path),
            "-vn",
            "-ac", "1",
            "-ar", "16000",
            "-c:a", "flac",
            str(output_path),
        ],
        timeout=3600,
    )

    if not Path(output_path).exists():
        raise RuntimeError("Audio extraction failed.")

    return output_path


def download_from_url(url, folder):
    try:
        import yt_dlp
    except ImportError:
        raise RuntimeError(
            "yt-dlp is not installed. Install it using: uv add yt-dlp"
        )

    output_template = str(
        Path(folder) / "downloaded_media.%(ext)s"
    )

    options = {
        "format": "bestaudio/best",
        "outtmpl": output_template,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "max_filesize": MAX_UPLOAD_MB * 1024 * 1024,
    }

    def run_download(download_options):
        with yt_dlp.YoutubeDL(download_options) as downloader:
            information = downloader.extract_info(
                url,
                download=False,
            )

            duration = information.get("duration")

            if duration and duration > MAX_DURATION_SECONDS:
                raise RuntimeError(
                    "The media is longer than the 2-hour limit."
                )

            downloader.download([url])

    try:
        run_download(options)
    except Exception as first_error:
        error_text = str(first_error).lower()
        is_youtube = "youtube.com" in url.lower() or "youtu.be" in url.lower()
        needs_browser_cookies = (
            "sign in to confirm" in error_text
            or "not a bot" in error_text
            or "cookies-from-browser" in error_text
            or "confirm you're not a bot" in error_text
        )

        if not (is_youtube and needs_browser_cookies):
            raise

        # Remove any incomplete download before retrying.
        for partial_file in Path(folder).glob("downloaded_media.*"):
            try:
                partial_file.unlink()
            except OSError:
                pass

        cookie_options = dict(options)
        cookie_options["cookiesfrombrowser"] = ("chrome",)

        try:
            run_download(cookie_options)
        except Exception as cookie_error:
            raise RuntimeError(
                "YouTube requires browser verification. VoxAI tried using "
                "your Chrome cookies but could not download the video. "
                "Close all Chrome windows completely and try again. "
                "Make sure you are signed in to YouTube in Chrome. "
                f"Details: {cookie_error}"
            ) from cookie_error

    files = list(Path(folder).glob("downloaded_media.*"))

    if not files:
        raise RuntimeError(
            "No downloaded media file was found."
        )

    return files[0]


# =========================================================
# WHISPER MODEL
# =========================================================

@st.cache_resource(show_spinner=False)
def load_whisper_model(model_size, device, compute_type):
    from faster_whisper import WhisperModel

    local_model = Path(
        r"C:\Users\stars\VoxAI_models\small-local"
    )

    if (
        model_size == "small"
        and (local_model / "model.bin").exists()
    ):
        model_source = str(local_model)
    else:
        model_source = model_size

    if device == "cuda":
        compute_type = "float16"

    return WhisperModel(
        model_source,
        device=device,
        compute_type=compute_type,
        cpu_threads=max(1, (os.cpu_count() or 4) - 1) if device == "cpu" else 4,
        num_workers=1,
    )


def get_device():
    if DEVICE_SETTING == "cpu":
        return "cpu"

    if DEVICE_SETTING == "cuda":
        import ctranslate2

        if ctranslate2.get_cuda_device_count() < 1:
            raise RuntimeError(
                "CUDA is unavailable. Change DEVICE=cpu in .env."
            )

        return "cuda"

    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda"
    except Exception:
        pass

    return "cpu"


# =========================================================
# SPEAKER DIARIZATION
# =========================================================

def detect_speakers(audio_path):
    """
    Returns speaker time intervals.

    Requires:
      - pyannote.audio
      - HF_TOKEN in .env
      - Access to the pyannote speaker diarization model
    """

    if not HF_TOKEN:
        raise RuntimeError(
            "HF_TOKEN is missing. Add your Hugging Face token "
            "to .env and accept the pyannote model conditions."
        )

    try:
        import torch
        from pyannote.audio import Pipeline
    except ImportError as error:
        raise RuntimeError(
            "Speaker diarization packages are missing. "
            "Install pyannote.audio and torch."
        ) from error

    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-community-1",
        token=HF_TOKEN,
    )

    if pipeline is None:
        raise RuntimeError(
            "Could not load the speaker diarization model."
        )

    if torch.cuda.is_available():
        pipeline.to(torch.device("cuda"))

    result = pipeline(str(audio_path))

    diarization = getattr(
        result,
        "speaker_diarization",
        result,
    )

    intervals = []

    for segment, _, speaker in diarization.itertracks(
        yield_label=True
    ):
        intervals.append({
            "start": float(segment.start),
            "end": float(segment.end),
            "speaker": str(speaker),
        })

    if not intervals:
        raise RuntimeError(
            "The diarization model did not detect speaker intervals."
        )

    # Convert internal speaker IDs into readable labels.
    speaker_ids = []

    for item in intervals:
        if item["speaker"] not in speaker_ids:
            speaker_ids.append(item["speaker"])

    speaker_names = {
        speaker_id: f"Person {index + 1}"
        for index, speaker_id in enumerate(speaker_ids)
    }

    for item in intervals:
        item["speaker"] = speaker_names[item["speaker"]]

    return intervals


def assign_speakers_to_segments(segments, speaker_intervals):
    for segment in segments:
        start = segment["start"]
        end = segment["end"]

        best_speaker = "Speaker not identified"
        best_overlap = 0.0

        for interval in speaker_intervals:
            overlap = max(
                0,
                min(end, interval["end"])
                - max(start, interval["start"]),
            )

            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = interval["speaker"]

        # Assign a speaker only when the diarization interval overlaps
        # the transcript segment. This avoids false Person 1 labels.
        if best_overlap >= 0.10:
            segment["speaker"] = best_speaker
        else:
            segment["speaker"] = "Speaker not identified"

    return segments


# =========================================================
# TRANSCRIPTION
# =========================================================

def transcribe_audio(model, audio_path, language_code):
    segment_generator, information = model.transcribe(
        str(audio_path),
        language=language_code,
        task="transcribe",
        beam_size=1,
        best_of=1,
        temperature=0.0,
        vad_filter=True,
        vad_parameters={
            "min_silence_duration_ms": 400,
            "speech_pad_ms": 400,
        },
        condition_on_previous_text=False,
        repetition_penalty=1.05,
        compression_ratio_threshold=2.4,
        log_prob_threshold=-1.0,
        no_speech_threshold=0.6,
    )

    segments = []

    progress = st.progress(0)
    status = st.empty()

    duration = getattr(information, "duration", 0) or 0

    for item in segment_generator:
        text = item.text.strip()

        if not text:
            continue

        segments.append({
            "start": float(item.start),
            "end": float(item.end),
            "text": text,
            "speaker": "Speaker not identified",
        })

        if duration > 0:
            progress.progress(
                min(
                    1.0,
                    max(0.0, item.end / duration),
                )
            )

        status.caption(
            f"Transcribing... {format_time(item.end)}"
        )

    progress.progress(1.0)
    status.success("Transcription completed.")

    return segments, information



def transliterate_segments_to_thanglish(segments):
    """Convert Tamil-script transcript text into Roman-letter Thanglish.

    English words, punctuation, timestamps and speaker labels are preserved.
    Original Whisper text is retained in each segment as ``original_text``.
    """
    if not segments:
        return segments

    client = get_groq_client()
    batch_size = 80

    for start_index in range(0, len(segments), batch_size):
        batch = segments[start_index:start_index + batch_size]
        payload = [
            {"id": start_index + offset, "text": item.get("text", "")}
            for offset, item in enumerate(batch)
        ]

        prompt = f"""
You are a Tamil-English (Thanglish) transliteration engine.
Convert each Tamil-script sentence into natural spoken Tamil written
ONLY with English/Roman letters (Thanglish).

Rules:
- This is transliteration, not translation. Keep the same meaning and wording.
- Keep existing English words, names, numbers and technical terms in English.
- Render Tamil words in familiar Roman Tamil spelling, e.g.:
  "ஒரு நாள் சந்தேகம் வந்து" -> "Oru naal sandhegam vandhu"
  "விவசாயியிடம்" -> "vivasaayidam"
  "அதனால்" -> "adhanaal"
- Do not output Tamil script.
- Do not summarize, correct, expand, or omit words.
- Preserve punctuation where possible.
- Return valid JSON only, in this exact structure:
  {{"segments": [{{"id": 0, "text": "Roman Thanglish text"}}]}}
- Return exactly one item for every input id, in the same order.

INPUT:
{json.dumps(payload, ensure_ascii=False)}
"""

        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Convert Tamil-script transcript to Roman-letter "
                        "Thanglish. Preserve content and return valid JSON only."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            response_format={"type": "json_object"},
        )

        raw = response.choices[0].message.content.strip()
        try:
            result = json.loads(raw)
        except json.JSONDecodeError as error:
            raise RuntimeError(
                "Thanglish conversion returned invalid data. "
                "Please retry the transcription."
            ) from error

        converted_items = result.get("segments", [])
        converted_by_id = {}
        for entry in converted_items:
            try:
                converted_by_id[int(entry["id"])] = str(entry["text"]).strip()
            except (KeyError, TypeError, ValueError):
                continue

        for offset, item in enumerate(batch):
            item_id = start_index + offset
            converted = converted_by_id.get(item_id, "")
            if not converted:
                raise RuntimeError(
                    "Thanglish conversion missed a transcript segment. "
                    "Please retry the transcription."
                )
            item["original_text"] = item.get("text", "")
            item["text"] = converted

    return segments


def build_original_transcript(segments):
    original_segments = []
    for item in segments:
        copied = dict(item)
        copied["text"] = item.get("original_text", item.get("text", ""))
        original_segments.append(copied)
    return build_transcript(original_segments)


def build_transcript(segments):
    lines = []

    for item in segments:
        speaker = item.get("speaker", "Person 1")

        lines.append(
            f"[{format_time(item['start'])} - "
            f"{format_time(item['end'])}] "
            f"{speaker}: {item['text']}"
        )

    return "\n".join(lines)


# =========================================================
# GROQ AI
# =========================================================

def get_groq_client():
    if not GROQ_API_KEY:
        raise RuntimeError(
            "Groq API key is missing. Add GROQ_API_KEY to .env."
        )

    from groq import Groq

    return Groq(api_key=GROQ_API_KEY)


def language_instruction(language):
    instructions = {
        "thanglish": (
            "Respond ONLY in natural, conversational Thanglish: Tamil "
            "spoken naturally but written using English/Roman letters. "
            "Use familiar everyday forms such as 'indha', 'enna', "
            "'pannirukaanga', 'romba', 'irukku', and 'apram'. Keep common "
            "technical words such as project, model, audio, video, report, "
            "and accuracy in English. Do NOT use Tamil script. Avoid stiff "
            "word-for-word translation and use fluent, readable spoken "
            "Thanglish. Preserve names, numbers, timestamps, and speaker labels."
        ),
        "tamil": (
            "Respond in clear, natural Tamil using Tamil script. "
            "Keep necessary technical terms in English."
        ),
        "english": (
            "Respond in clear, professional English."
        ),
    }

    return instructions.get(
        language,
        instructions["thanglish"],
    )


def generate_report(transcript, language):
    client = get_groq_client()

    instruction = language_instruction(language)

    prompt = f"""
You are VoxAI, an audio and video analysis assistant.

Analyze the following timestamped transcript and create a
professional, detailed report.

{instruction}

Use these report sections:

1. REPORT TITLE
2. EXECUTIVE SUMMARY
3. MAIN TOPICS DISCUSSED
4. IMPORTANT POINTS
5. DETAILED DISCUSSION
6. SPEAKER-WISE SUMMARY
7. IMPORTANT DECISIONS OR ACTION ITEMS
8. CONCLUSION

Rules:
- Use only information supported by the transcript.
- Do not invent facts, names, decisions, or events.
- Preserve the speaker labels such as Person 1 and Person 2.
- Mention timestamps when useful.
- If information is unavailable, write "Not mentioned".
- Make the report readable and professional.

TRANSCRIPT:

{transcript[:45000]}
"""

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You create accurate reports from audio "
                    "and video transcripts."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        temperature=0.2,
    )

    return response.choices[0].message.content.strip()


def ask_chatbot(question, transcript, report, language, history):
    client = get_groq_client()

    instruction = language_instruction(language)

    messages = [
        {
            "role": "system",
            "content": f"""
You are VoxAI's transcript-based AI assistant.

{instruction}

Answer questions using the provided transcript and report.

Rules:
- Use the transcript as your primary source.
- Do not invent information.
- If the answer is unavailable, clearly say:
  "The recording does not provide this information."
- Include timestamps when possible.
- Identify speakers using Person 1, Person 2, etc.
- Give clear, useful answers.
- Do not claim that you retrained the Whisper model.
""",
        },
        {
            "role": "user",
            "content": f"""
TRANSCRIPT:
{transcript[:35000]}

GENERATED REPORT:
{report[:12000]}
""",
        },
    ]

    # Keep only recent chat messages.
    messages.extend(history[-8:])

    messages.append({
        "role": "user",
        "content": question,
    })

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages,
        temperature=0.2,
    )

    return response.choices[0].message.content.strip()


# =========================================================
# DOWNLOADABLE REPORTS
# =========================================================

def create_text_report(
    source_name,
    transcript,
    report,
    language,
    detected_language,
):
    return f"""
VOXAI - AUDIO / VIDEO ANALYSIS REPORT

File: {source_name}
Generated: {datetime.now().strftime("%d-%m-%Y %H:%M")}
Detected speech language: {detected_language}
Report language: {language}

==================================================
AUTOMATIC REPORT
==================================================

{report}

==================================================
TIMESTAMPED TRANSCRIPT
==================================================

{transcript}

==================================================
Generated by VoxAI
==================================================
"""


def create_pdf_report(
    source_name,
    transcript,
    report,
    language,
    detected_language,
):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_CENTER
    from reportlab.platypus import (
        SimpleDocTemplate,
        Paragraph,
        Spacer,
        PageBreak,
    )
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from xml.sax.saxutils import escape

    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=42,
        leftMargin=42,
        topMargin=45,
        bottomMargin=45,
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "VoxTitle",
        parent=styles["Title"],
        fontSize=22,
        textColor=colors.HexColor("#203d70"),
        alignment=TA_CENTER,
        spaceAfter=18,
    )

    heading_style = ParagraphStyle(
        "VoxHeading",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#244f91"),
        spaceBefore=14,
        spaceAfter=8,
    )

    body_style = ParagraphStyle(
        "VoxBody",
        parent=styles["BodyText"],
        fontSize=9,
        leading=14,
        spaceAfter=6,
    )

    # Try a Windows Unicode font for Tamil support.
    font_paths = [
        r"C:\Windows\Fonts\Nirmala.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ]

    for font_path in font_paths:
        if os.path.exists(font_path):
            try:
                pdfmetrics.registerFont(
                    TTFont("VoxUnicode", font_path)
                )

                body_style.fontName = "VoxUnicode"
                heading_style.fontName = "VoxUnicode"
                title_style.fontName = "VoxUnicode"
                break
            except Exception:
                pass

    story = [
        Paragraph("VOXAI ANALYSIS REPORT", title_style),
        Paragraph(
            f"<b>File:</b> {escape(source_name)}",
            body_style,
        ),
        Paragraph(
            f"<b>Generated:</b> "
            f"{datetime.now().strftime('%d-%m-%Y %H:%M')}",
            body_style,
        ),
        Paragraph(
            f"<b>Detected speech language:</b> "
            f"{escape(detected_language)}",
            body_style,
        ),
        Paragraph(
            f"<b>Report language:</b> {escape(language)}",
            body_style,
        ),
        Spacer(1, 18),
        Paragraph("AUTOMATIC REPORT", heading_style),
    ]

    for line in report.splitlines():
        clean = escape(line.strip())

        if not clean:
            story.append(Spacer(1, 5))
        elif re.match(r"^\d+\.", line.strip()) or line.strip().isupper():
            story.append(
                Paragraph(clean, heading_style)
            )
        else:
            story.append(
                Paragraph(clean, body_style)
            )

    story.extend([
        PageBreak(),
        Paragraph("TIMESTAMPED TRANSCRIPT", heading_style),
    ])

    for line in transcript.splitlines():
        story.append(
            Paragraph(
                escape(line),
                body_style,
            )
        )

    doc.build(story)

    buffer.seek(0)
    return buffer.getvalue()


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:
    st.markdown("## 🎙️ VoxAI")
    st.caption("Intelligent Audio & Video Analysis")

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Transcription",
            "AI Chatbot",
            "Reports",
            "Settings",
        ],
    )

    st.divider()

    st.markdown("### Language Settings")

    selected_output_language = st.selectbox(
        "AI response and report language",
        list(LANGUAGE_OPTIONS.keys()),
        index=0,
        key="output_language",
    )

    st.caption(
        "Default: Thanglish. Change this whenever required."
    )

    st.divider()

    st.markdown("### System")
    st.caption(f"AI model: {GROQ_MODEL}")
    st.caption(f"Whisper model: {MODEL_SIZE}")
    st.caption("Maximum duration: 2 hours")


# =========================================================
# DASHBOARD
# =========================================================

if page == "Dashboard":

    st.markdown(
        """
        <div class="hero">
            <h1>🎙️ VoxAI Intelligence Studio</h1>
            <p>
            Convert audio and video into timestamped transcripts,
            speaker-wise conversations, AI reports and intelligent answers.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Transcription",
            "Available",
            "Whisper AI",
        )

    with col2:
        st.metric(
            "AI Report",
            "Automatic",
            "Groq AI",
        )

    with col3:
        st.metric(
            "Speaker Detection",
            "Optional",
            "Pyannote AI",
        )

    st.markdown("### VoxAI Features")

    feature_cols = st.columns(2)

    with feature_cols[0]:
        st.markdown(
            """
            <div class="section-card">
                <h3>🎧 Smart Transcription</h3>
                <p>Convert audio and video into text with timestamps.</p>
                <p>Supports multiple speech languages.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="section-card">
                <h3>🧑‍🤝‍🧑 Speaker Identification</h3>
                <p>Identify different voices and label them Person 1,
                Person 2, and so on.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with feature_cols[1]:
        st.markdown(
            """
            <div class="section-card">
                <h3>🤖 AI Chatbot</h3>
                <p>Ask questions about the uploaded recording.</p>
                <p>Receive answers in Thanglish, Tamil or English.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="section-card">
                <h3>📄 Automatic Reports</h3>
                <p>Generate summaries, key points, speaker-wise
                discussions and downloadable PDF/TXT reports.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if st.session_state.transcript:
        st.success(
            f"Previous transcription available: "
            f"{st.session_state.source_name}"
        )


# =========================================================
# TRANSCRIPTION PAGE
# =========================================================

elif page == "Transcription":

    st.markdown("## 🎧 Audio & Video Transcription")

    st.write(
        "Upload a recording or provide a media URL."
    )

    upload_mode = st.radio(
        "Input type",
        ["Upload File", "Media URL"],
        horizontal=True,
    )

    uploaded_file = None
    media_url = ""

    if upload_mode == "Upload File":

        uploaded_file = st.file_uploader(
            "Upload audio or video",
            type=AUDIO_EXTENSIONS + VIDEO_EXTENSIONS,
        )

    else:
        media_url = st.text_input(
            "Enter a public media URL",
            placeholder="https://example.com/video",
        )

        st.caption(
            "DRM-protected websites cannot be downloaded by VoxAI."
        )

    col1, col2 = st.columns(2)

    with col1:
        selected_model = st.selectbox(
            "Whisper model",
            ["small", "medium", "large-v3"],
            index=0,
        )

    with col2:
        selected_language = st.selectbox(
            "Speech language",
            list(WHISPER_LANGUAGES.keys()),
            index=0,
        )

    enable_diarization = st.checkbox(
        "Enable speaker identification",
        value=os.getenv(
            "ENABLE_SPEAKER_DIARIZATION",
            "false",
        ).lower() == "true",
        help=(
            "Requires a Hugging Face token and access "
            "to the pyannote diarization model."
        ),
    )

    st.info(
        "Fast mode is selected by default using the small Whisper model. "
        "Choose medium or large-v3 when accuracy matters more than speed. "
        "Speaker identification is optional and off by default to save time. "
        "Select Thanglish to convert Tamil-script speech into Roman-letter Thanglish. "
        "The original Tamil transcript is also available to download."
    )

    start_button = st.button(
        "🚀 Start Transcription & Generate Report",
        use_container_width=True,
    )

    if start_button:

        if upload_mode == "Upload File" and uploaded_file is None:
            st.error("Please upload an audio or video file.")

        elif upload_mode == "Media URL" and not media_url.strip():
            st.error("Please enter a media URL.")

        else:

            try:
                with tempfile.TemporaryDirectory() as temp_dir:

                    temp_folder = Path(temp_dir)

                    # -------------------------------------
                    # GET INPUT MEDIA
                    # -------------------------------------

                    with st.spinner("Preparing media..."):

                        if upload_mode == "Upload File":

                            if uploaded_file.size > (
                                MAX_UPLOAD_MB * 1024 * 1024
                            ):
                                raise RuntimeError(
                                    f"File exceeds {MAX_UPLOAD_MB} MB."
                                )

                            original_name = uploaded_file.name

                            input_path = (
                                temp_folder / original_name
                            )

                            with open(input_path, "wb") as file:
                                file.write(
                                    uploaded_file.getbuffer()
                                )

                        else:

                            input_path = download_from_url(
                                media_url,
                                temp_folder,
                            )

                            original_name = input_path.name

                        duration = get_media_duration(
                            input_path
                        )

                        if duration > MAX_DURATION_SECONDS:
                            raise RuntimeError(
                                "The recording exceeds the 2-hour limit."
                            )

                    # -------------------------------------
                    # PREPARE AUDIO
                    # -------------------------------------

                    audio_path = temp_folder / "processed_audio.flac"

                    with st.spinner("Preparing audio for Whisper..."):
                        extract_audio(
                            input_path,
                            audio_path,
                        )

                    # -------------------------------------
                    # LOAD WHISPER
                    # -------------------------------------

                    with st.spinner("Loading Whisper model..."):

                        device = get_device()

                        compute_type = (
                            COMPUTE_TYPE_SETTING
                            if device == "cpu"
                            else "float16"
                        )

                        whisper_model = load_whisper_model(
                            selected_model,
                            device,
                            compute_type,
                        )

                    # -------------------------------------
                    # TRANSCRIBE
                    # -------------------------------------

                    st.markdown("### Transcription Progress")

                    speech_language_code = WHISPER_LANGUAGES[selected_language]
                    if speech_language_code == "thanglish":
                        # Thanglish is Tamil-English mixed speech; Whisper uses Tamil
                        # recognition, then VoxAI converts Tamil script to Roman letters.
                        speech_language_code = "ta"

                    segments, information = transcribe_audio(
                        whisper_model,
                        audio_path,
                        speech_language_code,
                    )

                    if not segments:
                        raise RuntimeError(
                            "No speech was detected in this recording."
                        )

                    detected_language = getattr(
                        information,
                        "language",
                        "Unknown",
                    )

                    detected_probability = getattr(
                        information,
                        "language_probability",
                        0,
                    )

                    # -------------------------------------
                    # SPEAKER IDENTIFICATION
                    # -------------------------------------

                    diarization_status = "Not enabled"

                    if enable_diarization:

                        try:
                            with st.spinner(
                                "Detecting different speakers..."
                            ):

                                speaker_intervals = detect_speakers(
                                    audio_path
                                )

                                segments = assign_speakers_to_segments(
                                    segments,
                                    speaker_intervals,
                                )

                                unique_speakers = sorted(
                                    {
                                        item["speaker"]
                                        for item in segments
                                    }
                                )

                                diarization_status = (
                                    f"Detected {len(unique_speakers)} speakers"
                                )

                        except Exception as diarization_error:

                            diarization_status = (
                                "Speaker detection unavailable: "
                                + str(diarization_error)
                            )

                            st.warning(diarization_status)

                    # -------------------------------------
                    # THANG LISH TRANSLITERATION
                    # -------------------------------------

                    if selected_language == "Thanglish (Tamil + English mixed)":
                        with st.spinner(
                            "Converting Tamil script into Roman-letter Thanglish..."
                        ):
                            segments = transliterate_segments_to_thanglish(
                                segments
                            )

                    # -------------------------------------
                    # BUILD TRANSCRIPT
                    # -------------------------------------

                    transcript = build_transcript(segments)
                    original_transcript = build_original_transcript(segments)

                    # -------------------------------------
                    # AUTOMATIC REPORT
                    # -------------------------------------

                    report_language = LANGUAGE_OPTIONS[
                        selected_output_language
                    ]

                    with st.spinner(
                        "Generating your AI report..."
                    ):

                        report = generate_report(
                            transcript,
                            report_language,
                        )

                    # -------------------------------------
                    # SAVE RESULTS TO SESSION
                    # -------------------------------------

                    st.session_state.transcript = transcript
                    st.session_state.original_transcript = original_transcript
                    st.session_state.segments = segments
                    st.session_state.report = report
                    st.session_state.source_name = original_name
                    st.session_state.detected_language = (
                        f"{detected_language} "
                        f"({detected_probability:.0%} confidence)"
                    )
                    st.session_state.duration = duration
                    st.session_state.diarization_status = (
                        diarization_status
                    )
                    st.session_state.chat_history = []

                    st.success(
                        "Transcription and automatic report completed!"
                    )

                    st.info(
                        "Your results are available in the "
                        "Reports and AI Chatbot sections."
                    )

            except Exception as error:
                st.error(
                    f"Transcription failed: {str(error)}"
                )


    # Display existing transcript.
    if st.session_state.transcript:

        st.divider()

        st.markdown("### Transcript")

        st.caption(
            f"File: {st.session_state.source_name}"
        )

        st.caption(
            f"Detected language: "
            f"{st.session_state.detected_language}"
        )

        st.caption(
            f"Speaker detection: "
            f"{st.session_state.diarization_status}"
        )

        for item in st.session_state.segments:

            st.markdown(
                f"""
                <div class="speaker">
                    <b>{item.get("speaker", "Person 1")}</b>
                    <span class="small-muted">
                        &nbsp; {format_time(item["start"])}
                        - {format_time(item["end"])}
                    </span>
                    <br>
                    {item["text"]}
                </div>
                """,
                unsafe_allow_html=True,
            )


# =========================================================
# AI CHATBOT
# =========================================================

elif page == "AI Chatbot":

    st.markdown("## 🤖 VoxAI AI Assistant")

    st.write(
        "Ask questions about your uploaded audio or video."
    )

    if not st.session_state.transcript:

        st.warning(
            "Please complete a transcription first."
        )

    else:

        st.success(
            f"Connected to: {st.session_state.source_name}"
        )

        st.caption(
            "Current answer language: "
            + selected_output_language
        )

        for message in st.session_state.chat_history:

            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        with st.form("chat_form", clear_on_submit=True):

            question = st.text_input(
                "Ask VoxAI",
                placeholder=(
                    "Example: Indha recording la enna discuss pannanga?"
                ),
            )

            submitted = st.form_submit_button(
                "Send Message",
                use_container_width=True,
            )

        if submitted and question.strip():

            st.session_state.chat_history.append({
                "role": "user",
                "content": question,
            })

            with st.spinner("VoxAI is preparing your answer..."):

                try:

                    answer = ask_chatbot(
                        question,
                        st.session_state.transcript,
                        st.session_state.report,
                        LANGUAGE_OPTIONS[selected_output_language],
                        st.session_state.chat_history[:-1],
                    )

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                    })

                    st.rerun()

                except Exception as error:
                    st.error(
                        f"AI assistant error: {str(error)}"
                    )

        if st.button("Clear Chat History"):
            st.session_state.chat_history = []
            st.rerun()


# =========================================================
# REPORTS PAGE
# =========================================================

elif page == "Reports":

    st.markdown("## 📄 Automatic Reports & Downloads")

    if not st.session_state.transcript:

        st.warning(
            "No report is available. Complete a transcription first."
        )

    else:

        st.markdown(
            f"**Source:** {st.session_state.source_name}"
        )

        st.markdown(
            f"**Detected speech language:** "
            f"{st.session_state.detected_language}"
        )

        st.markdown(
            f"**Speaker detection:** "
            f"{st.session_state.diarization_status}"
        )

        st.divider()

        st.markdown("### AI-Generated Report")

        st.markdown(st.session_state.report)

        st.divider()

        st.markdown("### Download Files")

        output_language = LANGUAGE_OPTIONS[
            selected_output_language
        ]

        text_report = create_text_report(
            st.session_state.source_name,
            st.session_state.transcript,
            st.session_state.report,
            output_language,
            st.session_state.detected_language,
        )

        pdf_report = None

        try:
            pdf_report = create_pdf_report(
                st.session_state.source_name,
                st.session_state.transcript,
                st.session_state.report,
                output_language,
                st.session_state.detected_language,
            )
        except Exception as error:
            st.warning(
                f"PDF generation failed: {error}"
            )

        col1, col2 = st.columns(2)

        with col1:

            st.download_button(
                "⬇️ Download TXT Report",
                data=text_report,
                file_name="VoxAI_Report.txt",
                mime="text/plain",
                use_container_width=True,
            )

        with col2:

            if pdf_report:

                st.download_button(
                    "⬇️ Download PDF Report",
                    data=pdf_report,
                    file_name="VoxAI_Report.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )

        st.divider()

        st.markdown("### Download Transcript")

        st.download_button(
            "⬇️ Download Timestamped Transcript (Thanglish)",
            data=st.session_state.transcript,
            file_name="VoxAI_Transcript_Thanglish.txt",
            mime="text/plain",
            use_container_width=True,
        )

        if st.session_state.original_transcript and (
            st.session_state.original_transcript != st.session_state.transcript
        ):
            st.download_button(
                "⬇️ Download Original Tamil Transcript",
                data=st.session_state.original_transcript,
                file_name="VoxAI_Transcript_Original_Tamil.txt",
                mime="text/plain",
                use_container_width=True,
            )


# =========================================================
# SETTINGS PAGE
# =========================================================

elif page == "Settings":

    st.markdown("## ⚙️ VoxAI Settings")

    st.markdown("### AI Settings")

    st.write(f"Groq model: `{GROQ_MODEL}`")
    st.write(f"Whisper default model: `{MODEL_SIZE}` (fast mode)")
    st.write(f"Device setting: `{DEVICE_SETTING}`")
    st.write(f"Maximum upload size: `{MAX_UPLOAD_MB} MB`")
    st.write("Maximum recording duration: 2 hours")

    st.divider()

    st.markdown("### Speaker Identification Setup")

    st.write(
        "VoxAI uses pyannote.audio for speaker diarization."
    )

    st.write(
        "To enable it, install pyannote.audio, configure "
        "HF_TOKEN in .env, and accept the model's access conditions "
        "on Hugging Face."
    )

    st.markdown(
        "[Open the pyannote speaker diarization model]"
        "(https://huggingface.co/pyannote/speaker-diarization-community-1)"
    )

    st.divider()

    st.markdown("### API Configuration")

    if GROQ_API_KEY:
        st.success("Groq API key is configured.")
    else:
        st.error("Groq API key is missing.")

    if HF_TOKEN:
        st.success("Hugging Face token is configured.")
    else:
        st.warning(
            "Hugging Face token is not configured. "
            "Speaker identification will not work."
        )

    st.divider()

    st.markdown("### Privacy")

    st.write(
        "Transcription and session results are stored in the "
        "current Streamlit session. This version does not use "
        "a persistent database for history."
    )

    st.write(
        "Groq receives transcript content when generating "
        "AI reports and chatbot answers."
    )


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:#91a5c4; padding:12px;">
        <b>VoxAI</b> | Intelligent Audio & Video Analysis
        <br>
        Transcription • Speaker Identification • AI Reports • Chatbot
    </div>
    """,
    unsafe_allow_html=True,
)

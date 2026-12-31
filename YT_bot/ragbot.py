"""YouTube transcript summarizer and Q&A API.

Accepts a YouTube URL or a bare video ID per request, builds a small
RAG pipeline over that video's transcript (cached per video), and
exposes:

    GET  /           minimal web frontend
    GET  /health     liveness check (does not build any pipeline)
    POST /summarize  {"video_url": "..."} or {"video_id": "..."}
    POST /ask        {"question": "...", "video_url": "..."} (video optional)

The model and embeddings come from Hugging Face; set
HUGGINGFACEHUB_API_TOKEN in the environment or a local .env file.
"""

import os
import re
from threading import Lock
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge

DEFAULT_VIDEO_ID = "F0GQ0l2NfHA"
DEFAULT_MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
MAX_QUESTION_LENGTH = 4000
SUMMARY_CHUNK_CHARS = 12000
MAX_CACHED_VIDEOS = 4

_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtube-nocookie.com",
    "www.youtube-nocookie.com",
}
_SHORT_HOSTS = {"youtu.be", "www.youtu.be"}
_PATH_PREFIXES = ("shorts", "embed", "live", "v")


def parse_video_id(value):
    """Return the 11-character video ID from a URL or bare ID, else None."""
    if not isinstance(value, str):
        return None
    value = value.strip()
    if _VIDEO_ID_RE.match(value):
        return value
    if not value:
        return None
    candidate = value if "://" in value else f"https://{value}"
    try:
        parts = urlsplit(candidate)
    except ValueError:
        return None
    host = (parts.hostname or "").lower()
    path_parts = [part for part in parts.path.split("/") if part]
    video_id = None
    if host in _SHORT_HOSTS:
        if path_parts:
            video_id = path_parts[0]
    elif host in _YOUTUBE_HOSTS:
        if parts.path.rstrip("/") == "/watch":
            values = parse_qs(parts.query).get("v") or []
            video_id = values[0] if values else None
        elif len(path_parts) >= 2 and path_parts[0] in _PATH_PREFIXES:
            video_id = path_parts[1]
    if video_id and _VIDEO_ID_RE.match(video_id):
        return video_id
    return None


def chunk_merge(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def fetch_transcript(video_id):
    """Fetch and flatten a video's transcript text."""
    from youtube_transcript_api import YouTubeTranscriptApi

    transcript = YouTubeTranscriptApi().fetch(video_id)
    full_text = " ".join(entry.text for entry in transcript).strip()
    if not full_text:
        raise ValueError("The video transcript contains no text.")
    return full_text


def _build_model():
    from dotenv import load_dotenv
    from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

    load_dotenv()
    endpoint = HuggingFaceEndpoint(
        repo_id=os.getenv("HUGGINGFACE_MODEL_ID", DEFAULT_MODEL_ID),
        task="text-generation",
    )
    return ChatHuggingFace(llm=endpoint)


def build_chain(video_id=None, transcript_text=None):
    """Build a transcript Q&A chain for one video."""
    from langchain_chroma import Chroma
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import PromptTemplate
    from langchain_core.runnables import (
        RunnableLambda,
        RunnableParallel,
        RunnablePassthrough,
    )
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    video_id = video_id or default_video_id()
    full_text = transcript_text if transcript_text is not None else fetch_transcript(video_id)
    if not full_text.strip():
        raise ValueError("The video transcript contains no text.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.create_documents(splitter.split_text(full_text))

    vector_store = Chroma.from_documents(
        embedding=HuggingFaceEmbeddings(),
        documents=chunks,
        collection_name=f"youtube-{uuid4().hex}",
    )
    retriever = vector_store.as_retriever(search_type="mmr", kwargs={"k": 5})
    template = PromptTemplate(
        template="""You are a helpful assistant.
Answer ONLY from the provided transcript context.
If the context is insufficient, just say you don't know.

{context}
Question: {question}
""",
        input_variables=["context", "question"],
    )
    parallel = RunnableParallel(
        {
            "context": retriever | RunnableLambda(chunk_merge),
            "question": RunnablePassthrough(),
        }
    )
    return parallel | template | _build_model() | StrOutputParser()


def _split_for_summary(text, size=SUMMARY_CHUNK_CHARS):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary
        chunks.append(text[start:end].strip())
        start = end
    return [chunk for chunk in chunks if chunk]


def _model_text(model, prompt):
    result = model.invoke(prompt)
    content = getattr(result, "content", result)
    if not isinstance(content, str) or not content.strip():
        raise ValueError("The model returned an empty summary.")
    return content.strip()


def summarize_transcript(transcript_text, model=None):
    """Summarize a transcript, map-reducing when it is long."""
    if not isinstance(transcript_text, str) or not transcript_text.strip():
        raise ValueError("The video transcript contains no text.")
    model = model if model is not None else _build_model()
    chunks = _split_for_summary(transcript_text.strip())
    if len(chunks) == 1:
        return _model_text(
            model,
            "Summarize this YouTube video transcript concisely. Cover the main "
            "topic, the key points in order, and any conclusions. Use only "
            f"information from the transcript.\n\nTranscript:\n{chunks[0]}",
        )
    partials = [
        _model_text(
            model,
            "Summarize this section of a YouTube video transcript in a few "
            f"sentences, keeping concrete details.\n\nSection {index} of "
            f"{len(chunks)}:\n{chunk}",
        )
        for index, chunk in enumerate(chunks, start=1)
    ]
    joined = "\n\n".join(
        f"Section {index}: {partial}" for index, partial in enumerate(partials, start=1)
    )
    return _model_text(
        model,
        "Combine these section summaries of one YouTube video into a single "
        "concise summary covering the main topic, key points in order, and "
        f"conclusions. Do not add information.\n\n{joined}",
    )


def default_video_id():
    from dotenv import load_dotenv

    load_dotenv()
    configured = parse_video_id(os.getenv("YOUTUBE_VIDEO_ID", ""))
    return configured or DEFAULT_VIDEO_ID


# Per-video caches, bounded so a long-lived process does not grow forever.
_chains = {}
_transcripts = {}
_summaries = {}
_cache_lock = Lock()


def _remember(cache, video_id, value):
    cache[video_id] = value
    while len(cache) > MAX_CACHED_VIDEOS:
        cache.pop(next(iter(cache)))


def get_transcript(video_id):
    with _cache_lock:
        if video_id not in _transcripts:
            _remember(_transcripts, video_id, fetch_transcript(video_id))
        return _transcripts[video_id]


def get_chain(video_id):
    with _cache_lock:
        if video_id not in _chains:
            transcript = _transcripts.get(video_id)
            _remember(_chains, video_id, build_chain(video_id, transcript))
        return _chains[video_id]


def get_summary(video_id):
    with _cache_lock:
        if video_id not in _summaries:
            transcript = _transcripts.get(video_id)
            if transcript is None:
                transcript = fetch_transcript(video_id)
                _remember(_transcripts, video_id, transcript)
            _remember(_summaries, video_id, summarize_transcript(transcript))
        return _summaries[video_id]


# ------------------------------
# Flask API
# ------------------------------
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024


def _json_body():
    try:
        data = request.get_json(silent=True)
    except RequestEntityTooLarge:
        return None, (jsonify({"error": "The request body must be 64 KiB or smaller."}), 413)
    if not isinstance(data, dict):
        return None, (jsonify({"error": "A JSON object is required."}), 400)
    return data, None


def _requested_video_id(data, required):
    # Clients may send several of these fields with the unused ones blank
    # or null; the first usable (non-blank) value wins.
    raw = None
    for field in ("video_url", "video_id", "url"):
        value = data.get(field)
        if value is not None and not (isinstance(value, str) and not value.strip()):
            raw = value
            break
    if raw is None:
        if required:
            return None, (
                jsonify({"error": "A YouTube video_url or video_id is required."}),
                400,
            )
        return default_video_id(), None
    video_id = parse_video_id(raw)
    if video_id is None:
        return None, (
            jsonify({"error": "That does not look like a valid YouTube URL or video ID."}),
            400,
        )
    return video_id, None


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.post("/summarize")
def summarize():
    data, error = _json_body()
    if error:
        return error
    video_id, error = _requested_video_id(data, required=True)
    if error:
        return error
    try:
        summary = get_summary(video_id)
    except ValueError as exc:
        app.logger.warning("YouTube summary input failed (%s)", type(exc).__name__)
        return jsonify({"error": "That video's transcript contains no usable text."}), 422
    except Exception as exc:
        app.logger.warning("YouTube summary failed (%s)", type(exc).__name__)
        return jsonify(
            {"error": "The transcript or model is temporarily unavailable."}
        ), 503
    return jsonify({"video_id": video_id, "summary": summary})


@app.post("/ask")
def ask():
    data, error = _json_body()
    if error:
        return error
    question = data.get("question")
    if not isinstance(question, str) or not question.strip():
        return jsonify({"error": "A non-empty question is required."}), 400
    question = question.strip()
    if len(question) > MAX_QUESTION_LENGTH:
        return jsonify(
            {"error": f"The question must be {MAX_QUESTION_LENGTH} characters or fewer."}
        ), 400
    video_id, error = _requested_video_id(data, required=False)
    if error:
        return error
    try:
        chain = get_chain(video_id)
    except Exception as exc:
        app.logger.warning(
            "YouTube Q&A pipeline initialization failed (%s)", type(exc).__name__
        )
        return jsonify(
            {"error": "The transcript and model are temporarily unavailable."}
        ), 503
    try:
        answer = chain.invoke(question)
    except Exception as exc:
        app.logger.warning("YouTube Q&A pipeline could not answer (%s)", type(exc).__name__)
        return jsonify(
            {"error": "The model could not answer this question right now."}
        ), 502
    return jsonify({"video_id": video_id, "answer": answer})


if __name__ == "__main__":
    app.run(port=5000, debug=False)

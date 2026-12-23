# 🎥 YouTube Video Summarizer & Q&A

## Recruiter quick view

**Problem:** Finding answers within a long YouTube video can require searching an entire transcript.

**Approach:** Retrieve available video transcripts, split them into chunks, create embeddings, index them in Chroma and use retrieval-augmented generation to answer questions.

**Architecture:** YouTube transcript → chunking → embeddings → vector index → relevant context retrieval → LLM response → Flask API.

**Current scope:** Paste any YouTube URL or video ID to get a transcript summary (`POST /summarize`) or ask questions about that video (`POST /ask`), from a small web frontend or the JSON API. `GET /health` is a liveness check.

**Limitations to test:** Videos without accessible transcripts, multilingual transcripts, long-video processing, embedding quality and unsupported claims in generated answers.


<p align="center">
  <strong>Turn YouTube video transcripts into searchable knowledge using Retrieval-Augmented Generation (RAG) and Large Language Models.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white" alt="Flask"/>
  <img src="https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge" alt="LangChain"/>
  <img src="https://img.shields.io/badge/ChromaDB-Vector%20Database-2E8B57?style=for-the-badge" alt="ChromaDB"/>
  <img src="https://img.shields.io/badge/Hugging%20Face-LLM%20Integration-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Hugging Face"/>
</p>

## 📌 Overview

**YouTube Video Summarizer & Q&A** is a Python-based application that uses AI to make YouTube video content easier to explore and understand.

The project implements a **Retrieval-Augmented Generation (RAG)** pipeline that retrieves a video's transcript, divides it into smaller text chunks, converts the chunks into embeddings, and stores them in a Chroma vector database.

When a question is submitted, the system retrieves relevant transcript sections and passes them to a language model to generate a context-grounded answer.

A Flask REST API provides an endpoint for submitting questions and receiving answers in JSON format.

> **Current implementation:** Summarization (map-reduce over long transcripts), transcript-based question answering, a minimal web frontend at `/`, and a `/health` endpoint. Videos are chosen per request by URL or ID; pipelines are cached per video.

## ✨ Key Features

- 🎬 **YouTube Transcript Extraction:** Retrieves transcript text using `youtube-transcript-api`.
- ✂️ **Intelligent Text Chunking:** Splits transcript text into smaller sections with overlapping context.
- 🧠 **Text Embeddings:** Uses Hugging Face embeddings for semantic representation.
- 🗄️ **Vector Database:** Stores transcript chunks and embeddings in ChromaDB.
- 🔎 **Semantic Retrieval:** Uses Maximum Marginal Relevance (MMR) to retrieve relevant transcript passages.
- 🤖 **LLM Integration:** Uses Llama 3.1 8B Instruct through the Hugging Face endpoint integration.
- 🔗 **RAG Pipeline:** Connects document retrieval, prompt construction, language-model inference, and output parsing.
- 🌐 **Flask REST API + frontend:** `/summarize`, `/ask` and `/health` endpoints, plus a small web page at `/`.
- 🔗 **Any video per request:** Accepts watch/shorts/embed/live/`youtu.be` URLs or a bare 11-character video ID.
- 📚 **Context-Grounded Responses:** Instructs the language model to answer using the retrieved transcript context.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application development |
| Flask | REST API development |
| YouTube Transcript API | Transcript extraction |
| LangChain | RAG pipeline orchestration |
| ChromaDB | Vector storage and retrieval |
| Hugging Face Embeddings | Text embedding generation |
| Hugging Face Endpoint | Language-model inference |
| Llama 3.1 8B Instruct | Question-answer generation |
| python-dotenv | Environment variable management |

## 🏗️ System Architecture

The application follows a retrieval-augmented question-answering workflow.

1. **Transcript Extraction:** Fetches the transcript of the video named in the request (URL or ID).
2. **Text Preprocessing:** Splits the transcript into chunks of approximately 1,000 characters with 200 characters of overlap.
3. **Embedding Generation:** Converts the transcript chunks into vector embeddings.
4. **Vector Storage:** Stores the embedded documents in ChromaDB.
5. **Context Retrieval:** Retrieves up to five relevant chunks using MMR-based retrieval.
6. **Prompt Construction:** Combines retrieved context with the user's question.
7. **Answer Generation:** Sends the prompt to the configured Llama model.
8. **API Response:** Returns the generated answer as JSON through Flask.

## 🔄 RAG Workflow

```text
YouTube Video
      |
      v
Transcript Extraction
      |
      v
Text Chunking
      |
      v
Hugging Face Embeddings
      |
      v
ChromaDB Vector Store
      |
      v
User Question
      |
      v
Semantic Retrieval (MMR)
      |
      v
Retrieved Context + Question
      |
      v
Llama 3.1 via Hugging Face
      |
      v
Answer Returned by Flask API
```

## 📂 Project Structure

```text
YT-Video-summarizer/
│
├── README.md
├── .env.example
├── tests/
│   └── test_api_contract.py   # offline, mocked transcript + model
│
└── YT_bot/
    ├── ragbot.py
    ├── requirements_ragbot.txt
    └── templates/
        └── index.html
```

## ⚙️ Installation & Setup

### Prerequisites

- Python 3.10 or later recommended
- Git
- pip
- A Hugging Face access token with access to the configured model endpoint

### Step 1: Clone the repository

```bash
git clone https://github.com/sumitgole011/YT-Video-summarizer.git
cd YT-Video-summarizer
```

### Step 2: Create a virtual environment

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows**

```bash
python -m venv .venv
.venv\Scripts\activate
```

### Step 3: Install dependencies

```bash
pip install -r YT_bot/requirements_ragbot.txt
```

### Step 4: Configure your Hugging Face token

Copy the example and fill in your own token:

```bash
cp .env.example .env
```

```env
HUGGINGFACEHUB_API_TOKEN=your_huggingface_token
```

Optional: `HUGGINGFACE_MODEL_ID` overrides the model, and `YOUTUBE_VIDEO_ID` sets the default video for `/ask` requests that do not name one.

**Security:** Never upload your actual API token or other credentials to GitHub.

### Step 5: Run the application

From the repository root, execute:

```bash
python YT_bot/ragbot.py
```

The Flask app starts on port `5000`. Open `http://127.0.0.1:5000/` for the web frontend, or use the API below. Use videos with an accessible transcript.

## 🔌 API Documentation

### Health check

`GET /health` returns `{"status": "ok"}` without building any pipeline.

### Summarize a video

**Endpoint:** `POST /summarize`

```bash
curl -X POST http://127.0.0.1:5000/summarize \
  -H "Content-Type: application/json" \
  -d '{"video_url":"https://www.youtube.com/watch?v=F0GQ0l2NfHA"}'
```

`video_url` accepts watch/shorts/embed/live/`youtu.be` URLs; `video_id` accepts a bare 11-character ID. Response: `{"video_id": "...", "summary": "..."}`. Long transcripts are summarized section by section, then combined.

### Ask a question about the video

**Endpoint:** `/ask`

**Method:** `POST`

**Local URL:** `http://127.0.0.1:5000/ask`

**Request headers:**

```http
Content-Type: application/json
```

**Request body:**

```json
{
  "question": "What are the main concepts explained in this video?",
  "video_url": "https://youtu.be/F0GQ0l2NfHA"
}
```

`video_url`/`video_id` is optional for `/ask`; without it the `YOUTUBE_VIDEO_ID` default (or the built-in demo video) is used.

**Example using cURL:**

```bash
curl -X POST http://127.0.0.1:5000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"What are the main concepts explained in this video?"}'
```

**Example response:**

```json
{
  "video_id": "F0GQ0l2NfHA",
  "answer": "The generated answer based on the retrieved transcript context."
}
```

The response shown above illustrates the JSON structure; the actual answer depends on the selected video's transcript and the retrieved passages.

### Input validation and runtime notes

The `/ask` endpoint accepts a JSON object with a non-empty string `question` (up to 4,000 characters after trimming) and an optional `video_url`/`video_id`; `/summarize` requires a valid `video_url`/`video_id`. Invalid input returns HTTP 400, request bodies over 64 KiB return HTTP 413, an empty transcript returns HTTP 422 on `/summarize`, and transcript/model failures return HTTP 502/503 without provider details.

The Flask development server runs with debugging disabled. Use a production WSGI server for deployment. The first valid request for a video builds its transcript index/summary, which later requests for the same video reuse (bounded in-memory cache). A setup failure returns HTTP 503 and can be retried by a later request.

### Offline tests (no token or network)

```bash
python -m unittest discover -s tests -v
```

The tests mock transcript fetching and the model, and cover URL/ID parsing, `/health`, the frontend, `/summarize` (including long-transcript map-reduce) and `/ask` validation/caching/errors.

## 🧠 Key Concepts Demonstrated

- Retrieval-Augmented Generation (RAG)
- Semantic search and document retrieval
- Text embeddings and vector databases
- Recursive text splitting and overlapping chunks
- Maximum Marginal Relevance (MMR)
- LangChain runnable pipelines
- Large Language Model integration
- Flask API development
- Environment-based configuration

## 🔮 Future Enhancements

- Persist transcript embeddings across restarts (today the cache is in-memory and bounded).
- Add transcript citations and timestamps to answers.
- Add deployment documentation and a production WSGI setup.

## ⚠️ Current Limitations

- The transcript must be accessible through the transcript service.
- The first request for a video builds its vector store/summary, so it is slower than cached follow-ups.
- Answers depend on retrieved context and should be verified when accuracy is important.

## 👨‍💻 Author

**Sumit Gole**

- GitHub: [@sumitgole011](https://github.com/sumitgole011)
- Repository: [YT-Video-summarizer](https://github.com/sumitgole011/YT-Video-summarizer)

---

<p align="center">
  <strong>Making video knowledge more accessible with AI, semantic retrieval, and language models.</strong>
</p>

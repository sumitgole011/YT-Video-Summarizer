from threading import Lock
from uuid import uuid4

from flask import Flask, request, jsonify
from werkzeug.exceptions import RequestEntityTooLarge


def chunk_merge(docs):
    return '\n\n'.join([i.page_content for i in docs])


def build_chain():
    from youtube_transcript_api import YouTubeTranscriptApi
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_chroma import Chroma
    from langchain_core.prompts import PromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    from langchain_huggingface import ChatHuggingFace, HuggingFaceEmbeddings, HuggingFaceEndpoint
    from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
    from dotenv import load_dotenv

    load_dotenv()
    video_id = "F0GQ0l2NfHA"
    ytt_api = YouTubeTranscriptApi()
    transcript = ytt_api.fetch(video_id)
    full_text = " ".join(entry.text for entry in transcript).strip()
    if not full_text:
        raise ValueError("The video transcript contains no text.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.create_documents(splitter.split_text(full_text))

    llm = HuggingFaceEndpoint(repo_id="meta-llama/Llama-3.1-8B-Instruct", task='text-generation')
    model = ChatHuggingFace(llm=llm)
    embedding_model = HuggingFaceEmbeddings()
    vector_store = Chroma.from_documents(
        embedding=embedding_model,
        documents=chunks,
        collection_name=f"youtube-{uuid4().hex}",
    )

    retriever = vector_store.as_retriever(search_type='mmr', kwargs={'k': 5})

    template = PromptTemplate(
         template="""You are a helpful assistant.
                    Answer ONLY from the provided transcript context.
                    If the context is insufficient, just say you don't know.

                    {context}
                    Question: {question}
                    """,
        input_variables=['context','question']
    )

    parallel = RunnableParallel({
        'context': retriever | RunnableLambda(chunk_merge),
        'question': RunnablePassthrough()
    })

    parse = StrOutputParser()
    return parallel | template | model | parse


_chain = None
_chain_lock = Lock()


def get_chain():
    global _chain
    with _chain_lock:
        if _chain is None:
            _chain = build_chain()
        return _chain


# ------------------------------
# Flask API
# ------------------------------
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024
MAX_QUESTION_LENGTH = 4000

@app.route("/ask", methods=["POST"])
def ask():
    try:
        data = request.get_json(silent=True)
    except RequestEntityTooLarge:
        return jsonify({"error": "The request body must be 64 KiB or smaller."}), 413
    if not isinstance(data, dict):
        return jsonify({"error": "A JSON object is required."}), 400
    question = data.get("question")
    if not isinstance(question, str) or not question.strip():
        return jsonify({"error": "A non-empty question is required."}), 400
    question = question.strip()
    if len(question) > MAX_QUESTION_LENGTH:
        return jsonify({"error": f"The question must be {MAX_QUESTION_LENGTH} characters or fewer."}), 400
    try:
        chain = get_chain()
    except Exception as error:
        app.logger.warning("YouTube Q&A pipeline initialization failed (%s)", type(error).__name__)
        return jsonify({"error": "The transcript and model are temporarily unavailable."}), 503
    try:
        answer = chain.invoke(question)
    except Exception as error:
        app.logger.warning("YouTube Q&A pipeline could not answer (%s)", type(error).__name__)
        return jsonify({"error": "The model could not answer this question right now."}), 502
    return jsonify({"answer": answer})

if __name__ == "__main__":
    app.run(port=5000, debug=False)

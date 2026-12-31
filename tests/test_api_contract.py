"""Offline Flask checks for the YouTube summarizer/Q&A API.

Transcript fetching and the model are mocked, so no network or API
token is needed.
"""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableLambda

from YT_bot import ragbot

SOURCE = Path(__file__).resolve().parents[1] / "YT_bot" / "ragbot.py"
VIDEO_ID = "F0GQ0l2NfHA"


class ParseVideoIdTests(unittest.TestCase):
    def test_accepts_bare_id_and_common_url_shapes(self):
        cases = [
            VIDEO_ID,
            f"  {VIDEO_ID}  ",
            f"https://www.youtube.com/watch?v={VIDEO_ID}",
            f"https://www.youtube.com/watch?v={VIDEO_ID}&t=42s&list=PL123",
            f"https://youtube.com/watch?feature=share&v={VIDEO_ID}",
            f"https://m.youtube.com/watch?v={VIDEO_ID}",
            f"https://music.youtube.com/watch?v={VIDEO_ID}",
            f"https://youtu.be/{VIDEO_ID}",
            f"https://youtu.be/{VIDEO_ID}?si=abc123",
            f"www.youtube.com/watch?v={VIDEO_ID}",
            f"https://www.youtube.com/shorts/{VIDEO_ID}",
            f"https://www.youtube.com/embed/{VIDEO_ID}",
            f"https://www.youtube.com/live/{VIDEO_ID}?feature=share",
        ]
        for value in cases:
            with self.subTest(value=value):
                self.assertEqual(ragbot.parse_video_id(value), VIDEO_ID)

    def test_rejects_invalid_values(self):
        cases = [
            None,
            123,
            "",
            "   ",
            "too-short",
            f"{VIDEO_ID}extra",
            "https://www.youtube.com/watch",
            "https://www.youtube.com/watch?v=short",
            "https://www.youtube.com/feed/subscriptions",
            f"https://example.com/watch?v={VIDEO_ID}",
            f"https://youtube.com.evil.example/watch?v={VIDEO_ID}",
            f"https://youtu.be/",
            f"not a url {VIDEO_ID}",
        ]
        for value in cases:
            with self.subTest(value=value):
                self.assertIsNone(ragbot.parse_video_id(value))


class ApiContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = SOURCE.read_text(encoding="utf-8")
        cls.tree = ast.parse(cls.source)

    def setUp(self):
        ragbot._chains.clear()
        ragbot._transcripts.clear()
        ragbot._summaries.clear()
        self.client = ragbot.app.test_client()

    def test_routes_exist(self):
        names = [node.name for node in ast.walk(self.tree) if isinstance(node, ast.FunctionDef)]
        for name in ("index", "health", "summarize", "ask"):
            self.assertIn(name, names)

    def test_health_and_frontend_do_not_initialize_pipeline(self):
        with patch.object(ragbot, "build_chain") as build, patch.object(
            ragbot, "fetch_transcript"
        ) as fetch:
            health = self.client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json, {"status": "ok"})
            page = self.client.get("/")
            self.assertEqual(page.status_code, 200)
            self.assertIn(b"YouTube Video Summarizer", page.data)
            self.assertIn(b"/summarize", page.data)
            self.assertIn(b"/ask", page.data)
            build.assert_not_called()
            fetch.assert_not_called()

    def test_invalid_ask_requests_do_not_initialize_pipeline(self):
        with patch.object(ragbot, "build_chain") as build:
            for body in ({}, {"question": " "}, {"question": []}, []):
                self.assertEqual(self.client.post("/ask", json=body).status_code, 400)
            invalid_video = self.client.post(
                "/ask", json={"question": "Why?", "video_url": "https://example.com/x"}
            )
            self.assertEqual(invalid_video.status_code, 400)
            self.assertIn("valid YouTube URL", invalid_video.json["error"])
            build.assert_not_called()

    def test_oversized_requests_do_not_initialize_the_pipeline(self):
        with patch.object(ragbot, "build_chain") as build:
            too_long = self.client.post(
                "/ask", json={"question": "x" * (ragbot.MAX_QUESTION_LENGTH + 1)}
            )
            self.assertEqual(too_long.status_code, 400)
            self.assertIn("characters or fewer", too_long.json["error"])
            too_large = self.client.post("/ask", json={"question": "x" * (64 * 1024)})
            self.assertEqual(too_large.status_code, 413)
            self.assertIn("64 KiB", too_large.json["error"])
            build.assert_not_called()

    def test_ask_accepts_url_reuses_pipeline_and_trims_question(self):
        chain = Mock()
        chain.invoke.return_value = "Answer"
        with patch.object(ragbot, "build_chain", return_value=chain) as build:
            for _ in range(2):
                response = self.client.post(
                    "/ask",
                    json={
                        "question": "  Why?  ",
                        "video_url": f"https://youtu.be/{VIDEO_ID}?si=x",
                    },
                )
                self.assertEqual(
                    response.json, {"video_id": VIDEO_ID, "answer": "Answer"}
                )
            build.assert_called_once_with(VIDEO_ID, None)
            self.assertEqual(chain.invoke.call_count, 2)
            chain.invoke.assert_called_with("Why?")

    def test_ask_without_video_uses_default(self):
        chain = Mock()
        chain.invoke.return_value = "Answer"
        with patch.object(ragbot, "build_chain", return_value=chain) as build:
            response = self.client.post("/ask", json={"question": "Why?"})
            self.assertEqual(response.json["video_id"], ragbot.default_video_id())
            build.assert_called_once_with(ragbot.default_video_id(), None)

    def test_pipeline_initialization_failure_returns_503_and_can_retry(self):
        chain = Mock()
        chain.invoke.return_value = "Answer"
        with patch.object(
            ragbot,
            "build_chain",
            side_effect=[TimeoutError("provider details"), chain],
        ) as build:
            with self.assertLogs(ragbot.app.logger, level="WARNING") as log:
                failed = self.client.post(
                    "/ask", json={"question": "Why?", "video_id": VIDEO_ID}
                )
            self.assertEqual(failed.status_code, 503)
            self.assertEqual(
                failed.json,
                {"error": "The transcript and model are temporarily unavailable."},
            )
            self.assertNotIn("provider details", "\n".join(log.output))
            recovered = self.client.post(
                "/ask", json={"question": "Why?", "video_id": VIDEO_ID}
            )
            self.assertEqual(recovered.status_code, 200)
            self.assertEqual(recovered.json["answer"], "Answer")
            self.assertEqual(build.call_count, 2)

    def test_inference_failure_returns_json_and_keeps_the_initialized_pipeline(self):
        chain = Mock()
        chain.invoke.side_effect = [TimeoutError("provider details"), "Answer"]
        ragbot._chains[VIDEO_ID] = chain
        with patch.object(ragbot, "build_chain") as build:
            with self.assertLogs(ragbot.app.logger, level="WARNING") as log:
                response = self.client.post(
                    "/ask", json={"question": "Why?", "video_id": VIDEO_ID}
                )
            self.assertEqual(response.status_code, 502)
            self.assertEqual(
                response.json,
                {"error": "The model could not answer this question right now."},
            )
            self.assertNotIn("provider details", "\n".join(log.output))
            retry = self.client.post(
                "/ask", json={"question": "Why?", "video_id": VIDEO_ID}
            )
            self.assertEqual(retry.status_code, 200)
            self.assertEqual(retry.json["answer"], "Answer")
            build.assert_not_called()

    def test_summarize_requires_a_valid_video(self):
        with patch.object(ragbot, "fetch_transcript") as fetch:
            for body in ({}, {"video_url": " "}, {"video_url": "https://example.com/x"}, []):
                self.assertEqual(
                    self.client.post("/summarize", json=body).status_code, 400
                )
            fetch.assert_not_called()

    def test_blank_video_fields_do_not_shadow_a_valid_video_id(self):
        model = Mock()
        model.invoke.return_value = SimpleNamespace(content="A concise summary.")
        with patch.object(
            ragbot, "fetch_transcript", return_value="Transcript text."
        ) as fetch, patch.object(ragbot, "_build_model", return_value=model):
            for body in (
                {"video_url": "", "video_id": VIDEO_ID},
                {"video_url": None, "video_id": VIDEO_ID},
                {"video_url": "  ", "url": f"https://youtu.be/{VIDEO_ID}"},
            ):
                with self.subTest(body=body):
                    response = self.client.post("/summarize", json=body)
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.json["video_id"], VIDEO_ID)
            fetch.assert_called_once_with(VIDEO_ID)
            # A non-blank invalid value still errors instead of falling back.
            invalid = self.client.post(
                "/summarize",
                json={"video_url": "https://example.com/x", "video_id": VIDEO_ID},
            )
            self.assertEqual(invalid.status_code, 400)

    def test_summarize_accepts_url_and_caches_result(self):
        model = Mock()
        model.invoke.return_value = SimpleNamespace(content="A concise summary.")
        with patch.object(
            ragbot, "fetch_transcript", return_value="Transcript text about indexing."
        ) as fetch, patch.object(ragbot, "_build_model", return_value=model):
            for _ in range(2):
                response = self.client.post(
                    "/summarize",
                    json={"video_url": f"https://www.youtube.com/watch?v={VIDEO_ID}&t=9"},
                )
                self.assertEqual(
                    response.json,
                    {"video_id": VIDEO_ID, "summary": "A concise summary."},
                )
            fetch.assert_called_once_with(VIDEO_ID)
            model.invoke.assert_called_once()
            self.assertIn("Transcript text about indexing.", model.invoke.call_args.args[0])

    def test_summarize_failure_returns_503_without_provider_details(self):
        with patch.object(
            ragbot, "fetch_transcript", side_effect=TimeoutError("provider details")
        ):
            with self.assertLogs(ragbot.app.logger, level="WARNING") as log:
                response = self.client.post("/summarize", json={"video_id": VIDEO_ID})
            self.assertEqual(response.status_code, 503)
            self.assertNotIn("provider details", response.get_data(as_text=True))
            self.assertNotIn("provider details", "\n".join(log.output))

    def test_long_transcript_summary_map_reduces(self):
        model = Mock()
        model.invoke.side_effect = [
            SimpleNamespace(content="First part."),
            SimpleNamespace(content="Second part."),
            SimpleNamespace(content="Combined summary."),
        ]
        text = ("alpha " * 1500) + ("beta " * 1500)
        with patch.object(ragbot, "SUMMARY_CHUNK_CHARS", 6000):
            summary = ragbot.summarize_transcript(text, model=model)
        self.assertEqual(summary, "Combined summary.")
        self.assertEqual(model.invoke.call_count, 3)
        self.assertIn("First part.", model.invoke.call_args_list[2].args[0])
        self.assertIn("Second part.", model.invoke.call_args_list[2].args[0])

    def test_pipeline_builds_and_uses_indexed_transcript(self):
        class LocalEmbeddings(Embeddings):
            def embed_documents(self, texts):
                return [[1.0, 0.0] for _ in texts]

            def embed_query(self, text):
                return [1.0, 0.0]

        def respond(prompt):
            self.assertIn("What is covered?", prompt.to_string())
            return prompt.to_string()

        with patch(
            "youtube_transcript_api.YouTubeTranscriptApi.fetch",
            side_effect=[
                [SimpleNamespace(text="Transcript sample about indexing.")],
                [SimpleNamespace(text="Transcript sample about indexing updates.")],
            ],
        ) as fetch, patch(
            "langchain_huggingface.HuggingFaceEmbeddings",
            return_value=LocalEmbeddings(),
        ), patch("langchain_huggingface.HuggingFaceEndpoint"), patch(
            "langchain_huggingface.ChatHuggingFace",
            return_value=RunnableLambda(respond),
        ):
            original = ragbot.build_chain(VIDEO_ID)
            rebuilt = ragbot.build_chain("dQw4w9WgXcQ")
            self.assertEqual(
                [call.args for call in fetch.call_args_list],
                [(VIDEO_ID,), ("dQw4w9WgXcQ",)],
            )
            original_context = original.invoke("What is covered?")
            rebuilt_context = rebuilt.invoke("What is covered?")
            self.assertIn("Transcript sample about indexing.", original_context)
            self.assertNotIn("Transcript sample about indexing updates.", original_context)
            self.assertIn("Transcript sample about indexing updates.", rebuilt_context)
            self.assertNotIn("Transcript sample about indexing.", rebuilt_context)

    def test_blank_transcript_stops_before_embedding_setup(self):
        with patch(
            "youtube_transcript_api.YouTubeTranscriptApi.fetch",
            return_value=[SimpleNamespace(text=" \t ")],
        ), patch("langchain_huggingface.HuggingFaceEmbeddings") as embeddings:
            with self.assertRaisesRegex(ValueError, "transcript contains no text"):
                ragbot.build_chain(VIDEO_ID)
            embeddings.assert_not_called()

    def test_debug_disabled(self):
        self.assertIn("debug=False", self.source)

    def test_dependencies_are_pinned(self):
        root = SOURCE.parents[1]
        lines = [
            line.strip()
            for line in (root / "YT_bot" / "requirements_ragbot.txt")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        self.assertTrue(lines)
        for line in lines:
            with self.subTest(requirement=line):
                self.assertIn("==", line)

    def test_env_example_documents_token(self):
        root = SOURCE.parents[1]
        example = (root / ".env.example").read_text(encoding="utf-8")
        self.assertIn("HUGGINGFACEHUB_API_TOKEN", example)
        self.assertIn(".env", (root / ".gitignore").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()

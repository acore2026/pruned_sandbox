from __future__ import annotations

import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from aiohttp import FormData
from aiohttp.test_utils import TestClient, TestServer

from services.asr.config import AsrSettings
from services.asr.main import (
    _canonicalize_confirmation_text,
    _discovery_skills,
    _json_response,
    _public_intent,
    create_app,
)
from services.asr.service import (
    SpeechRecognizer,
    _collapse_repeated_text,
    _recognition_hints,
)


class FakeWhisperModel:
    def __init__(self, *_args, **kwargs) -> None:
        self.load_kwargs = kwargs
        self.transcribe_kwargs = None

    def transcribe(self, _path: str, **kwargs):
        self.transcribe_kwargs = kwargs
        return (
            iter(
                [
                    SimpleNamespace(start=0.0, end=0.8, text=" 帮我找"),
                    SimpleNamespace(start=0.8, end=1.5, text="黄色的狗 "),
                ]
            ),
            SimpleNamespace(language="zh", language_probability=0.99, duration=1.5),
        )


class SpeechRecognizerTest(IsolatedAsyncioTestCase):
    def test_confirmation_utterances_are_canonicalized_for_the_caller(self) -> None:
        for text in (
            "Confirm.", "Confirmed.", "confirmation", "confirming", "conform",
            "conformed", "affirmative", "Yes!", "please proceed", "can firm",
            "确认", "请确认一下", "确认 Confirm",
        ):
            with self.subTest(text=text):
                self.assertEqual("confirm", _canonicalize_confirmation_text(text))

        for text in ("unconfirmed", "The order was confirmed yesterday", "yes or no"):
            with self.subTest(text=text):
                self.assertEqual(text, _canonicalize_confirmation_text(text))

    def test_collapses_only_exact_duplicate_transcripts(self) -> None:
        self.assertEqual("派机器狗巡逻", _collapse_repeated_text("派机器狗巡逻 派机器狗巡逻"))
        self.assertEqual("确认", _collapse_repeated_text("确认确认"))
        self.assertEqual("前进 前进两步", _collapse_repeated_text("前进 前进两步"))

    def test_language_specific_hints_do_not_mix_languages(self) -> None:
        prompt, hotwords = _recognition_hints(
            "en",
            "中文提示 English prompt",
            "机器狗 patrol",
        )
        self.assertIn("smart-glasses", prompt or "")
        self.assertNotIn("机器狗", hotwords or "")

        prompt, hotwords = _recognition_hints(
            "",
            "中文提示 English prompt",
            "机器狗 patrol",
        )
        self.assertIsNone(prompt)
        self.assertIsNone(hotwords)

    async def test_json_response_keeps_chinese_readable(self) -> None:
        response = _json_response({"text": "派机器狗巡逻园区内A区域。"})
        self.assertIn('"text": "派机器狗巡逻园区内A区域。"', response.text)
        self.assertNotIn("\\u", response.text)

    async def test_public_patrol_intent_uses_business_slots(self) -> None:
        self.assertEqual(
            {
                "type": "TASK",
                "parameters": {"area": "A"},
            },
            _public_intent("patrol", "A区域", "discovery"),
        )

    async def test_discovery_intent_uses_scene_document_mappings(self) -> None:
        self.assertEqual(
            {
                "type": "VIDEO_TASK",
                "parameters": {},
            },
            _public_intent("video_task", "", "discovery"),
        )
        self.assertEqual(
            {
                "type": "OBJECT_RECOGNITION",
                "parameters": {},
            },
            _public_intent("object_recognition", "", "discovery"),
        )
        self.assertEqual(
            ["patrol", "camera"],
            _discovery_skills({"type": "TASK"}),
        )
        self.assertEqual(
            ["patrol", "camera"],
            _discovery_skills({"type": "VIDEO_TASK"}),
        )
        self.assertEqual(
            ["camera"],
            _discovery_skills({"type": "OBJECT_RECOGNITION"}),
        )

    async def test_runtime_public_intent_preserves_expel(self) -> None:
        self.assertEqual(
            {
                "executor": "robot dog",
                "type": "movement",
                "direction": "expel",
                "matched": True,
                "backend": "rules",
            },
            _public_intent("defense", "expel", "runtime"),
        )

    def test_runtime_public_intent_preserves_deter(self) -> None:
        for backend in ("rules", "qwen"):
            intent = _public_intent("defense", "deter", "runtime", backend)
            self.assertEqual({"executor": "robot dog", "type": "movement",
                              "direction": "deter", "matched": True,
                              "backend": backend}, intent)
        self.assertFalse(_public_intent("defense", "suspect", "runtime")["matched"])

    def test_runtime_rejects_removed_direction_from_remote_intent(self) -> None:
        for backend in ("rules", "qwen"):
            result = _public_intent("movement", "wave", "runtime", backend)
            self.assertEqual("other", result["type"])
            self.assertFalse(result["matched"])
            self.assertNotIn("direction", result)

    async def test_transcribe_returns_legacy_compatible_payload(self) -> None:
        created: list[FakeWhisperModel] = []

        def factory(*args, **kwargs):
            model = FakeWhisperModel(*args, **kwargs)
            created.append(model)
            return model

        with patch.dict(os.environ, {"ASR_MODEL": "tiny", "ASR_LANGUAGE": "zh"}, clear=True):
            settings = AsrSettings.from_env()
        recognizer = SpeechRecognizer(settings, model_factory=factory)
        with self.assertLogs("sandbox.asr", level="INFO") as captured:
            with tempfile.NamedTemporaryFile(suffix=".wav") as audio:
                result = await recognizer.transcribe(
                    Path(audio.name),
                    language=None,
                    session_id="session-1",
                    task_id="task-1",
                    source="test",
                    stop_reason=None,
                    original_filename="speech.wav",
                )

        self.assertEqual("帮我找 黄色的狗", result["text"])
        self.assertEqual(1500, result["durationMs"])
        self.assertEqual("speech.wav", result["audioFilename"])
        self.assertEqual("zh", created[0].transcribe_kwargs["language"])
        self.assertIn("园区巡逻", created[0].transcribe_kwargs["initial_prompt"])
        self.assertIn("机器狗", created[0].transcribe_kwargs["hotwords"])
        self.assertIn("向左", created[0].transcribe_kwargs["hotwords"])
        self.assertTrue(recognizer.health()["loaded"])
        health = recognizer.health()
        self.assertTrue(health["ready"])
        self.assertEqual("ready", health["status"])
        self.assertEqual("tiny", health["modelName"])
        self.assertEqual(result, health["latestTranscript"])
        self.assertIn("session_id=session-1", captured.output[0])
        self.assertIn('text="帮我找 黄色的狗"', captured.output[0])


class AsrPublicApiTest(IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        with patch.dict(
            os.environ,
            {
                "ASR_ENABLED": "true",
                "ASR_MODEL": "mock-whisper",
                "ASR_LANGUAGE": "en",
                "ASR_INTENT_URL": "",
                "ASR_INTENT_PROFILE": "discovery",
            },
            clear=True,
        ):
            settings = AsrSettings.from_env()
        self.model = FakeWhisperModel()
        recognizer = SpeechRecognizer(
            settings, model_factory=lambda *_args, **_kwargs: self.model
        )
        self.client = TestClient(TestServer(create_app(settings, recognizer)))
        await self.client.start_server()

    async def asyncTearDown(self) -> None:
        await self.client.close()

    async def test_discovery_response_uses_only_public_fields(self) -> None:
        upload = FormData()
        upload.add_field("request_id", "asr-001")
        upload.add_field("language", "zh")
        upload.add_field("file", b"mock-wave", filename="voice.wav")
        response = await self.client.post("/api/v1/transcribe", data=upload)

        self.assertEqual(200, response.status, await response.text())
        self.assertEqual(
            {
                "request_id": "asr-001",
                "text": "帮我找 黄色的狗",
                "intent": {
                    "type": "UNKNOWN",
                    "parameters": {},
                },
                "required_skills": [],
            },
            await response.json(),
        )

    async def test_discovery_response_canonicalizes_confirmed_transcript(self) -> None:
        def transcribe(_path: str, **kwargs):
            self.model.transcribe_kwargs = kwargs
            return (
                iter([SimpleNamespace(start=0.0, end=0.8, text=" Confirmed. ")]),
                SimpleNamespace(language="en", language_probability=0.99, duration=0.8),
            )

        upload = FormData()
        upload.add_field("request_id", "asr-confirmed")
        upload.add_field("file", b"mock-wave", filename="voice.wav")
        with patch.object(self.model, "transcribe", side_effect=transcribe):
            response = await self.client.post("/api/v1/transcribe", data=upload)

        self.assertEqual(200, response.status, await response.text())
        body = await response.json()
        self.assertEqual("confirm", body["text"])
        self.assertEqual({"type": "UNKNOWN", "parameters": {}}, body["intent"])

    async def test_request_id_is_required(self) -> None:
        upload = FormData()
        upload.add_field("file", b"mock-wave", filename="voice.wav")
        response = await self.client.post("/api/v1/transcribe", data=upload)
        self.assertEqual(400, response.status)
        self.assertEqual(
            "bad_request",
            (await response.json())["error"]["code"],
        )

    async def test_missing_and_empty_language_use_environment_default(self) -> None:
        for language, expected in ((None, "en"), ("", "en"), ("zh", "zh"), ("en", "en")):
            with self.subTest(language=language):
                upload = FormData()
                upload.add_field("request_id", "asr-language")
                if language is not None:
                    upload.add_field("language", language)
                upload.add_field("file", b"mock-wave", filename="voice.wav")
                response = await self.client.post("/api/v1/transcribe", data=upload)
                self.assertEqual(200, response.status, await response.text())
                self.assertEqual(expected, self.model.transcribe_kwargs["language"])

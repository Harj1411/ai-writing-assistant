"""Unit tests for the AI Writing Assistant (no live API calls required)."""

from __future__ import annotations

import io
import json
import os
import py_compile
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock, patch

import cli
import config
import formatter
import history
import providers
import templates

ROOT_DIR = Path(__file__).resolve().parent.parent


class _FakeHTTPResponse:
    def __init__(self, body: str) -> None:
        self._bytes = body.encode("utf-8")

    def read(self) -> bytes:
        return self._bytes

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None


class TestConfig(unittest.TestCase):
    def test_validate_temperature_bounds(self) -> None:
        self.assertEqual(config.validate_temperature(0), 0.0)
        self.assertEqual(config.validate_temperature(1.234), 1.23)
        self.assertEqual(config.validate_temperature("2.0"), 2.0)
        with self.assertRaises(ValueError):
            config.validate_temperature(-0.1)
        with self.assertRaises(ValueError):
            config.validate_temperature(2.1)
        with self.assertRaises(ValueError):
            config.validate_temperature("hot")

    def test_describe_temperature(self) -> None:
        self.assertIn("deterministic", config.describe_temperature(0.1).lower())
        self.assertIn("creative", config.describe_temperature(1.4).lower())
        self.assertIn("experimental", config.describe_temperature(1.9).lower())

    def test_load_dotenv_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                '# comment\nTEST_WA_A="hello"\nexport TEST_WA_B=world\nTEST_WA_EXISTING=new\n',
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"TEST_WA_EXISTING": "keep"}, clear=False):
                loaded = config.load_dotenv_file(env_file, override=False)
                self.assertEqual(loaded["TEST_WA_A"], "hello")
                self.assertEqual(loaded["TEST_WA_B"], "world")
                self.assertEqual(os.environ["TEST_WA_A"], "hello")
                self.assertEqual(os.environ["TEST_WA_EXISTING"], "keep")


class TestTemplates(unittest.TestCase):
    def test_all_four_templates_registered(self) -> None:
        keys = {t.key for t in templates.list_templates()}
        self.assertEqual(keys, {"blog", "email", "code", "social"})

    def test_blog_prompt_rendering(self) -> None:
        tpl = templates.get_template("blog")
        sys_p, user_p = tpl.build_prompt(
            {
                "topic": "Async Python in Practice",
                "word_count": 900,
                "seo_keywords": "python asyncio",
                "include_meta": True,
            }
        )
        self.assertIn("editorial writer", sys_p.lower())
        self.assertIn("Async Python in Practice", user_p)
        self.assertIn("900 words", user_p)
        self.assertIn("python asyncio", user_p)
        self.assertIn("meta description", user_p.lower())

    def test_email_prompt_rendering(self) -> None:
        tpl = templates.get_template("email")
        _, user_p = tpl.build_prompt(
            {
                "goal": "Schedule onboarding call",
                "recipient": "Acme Corp",
                "cta": "Reply with two times",
                "sender": "Sam",
            }
        )
        self.assertIn("Schedule onboarding call", user_p)
        self.assertIn("Acme Corp", user_p)
        self.assertIn("Reply with two times", user_p)
        self.assertIn("Sam", user_p)

    def test_code_prompt_rendering(self) -> None:
        tpl = templates.get_template("code")
        _, user_p = tpl.build_prompt(
            {
                "language": "Python",
                "code": "def add(a, b):\n    return a + b",
                "include_complexity": True,
            }
        )
        self.assertIn("```python", user_p)
        self.assertIn("def add(a, b):", user_p)
        self.assertIn("Complexity Analysis:** Yes", user_p)

    def test_social_prompt_rendering(self) -> None:
        tpl = templates.get_template("social")
        _, user_p = tpl.build_prompt(
            {
                "platform": "X / Twitter",
                "topic": "Launched v1.0",
                "variations": 2,
                "include_hashtags": False,
                "include_emojis": True,
            }
        )
        self.assertIn("X / Twitter", user_p)
        self.assertIn("2 social media post variation", user_p)
        self.assertIn("Hashtags:** No", user_p)
        self.assertIn("Emojis:** Yes", user_p)

    def test_missing_required_field_raises(self) -> None:
        tpl = templates.get_template("email")
        with self.assertRaises(ValueError):
            tpl.build_prompt({"recipient": "Team"})

    def test_invalid_select_and_bounds_raise(self) -> None:
        social = templates.get_template("social")
        with self.assertRaises(ValueError):
            social.build_prompt({"topic": "Hi", "platform": "MySpace"})
        with self.assertRaises(ValueError):
            social.build_prompt({"topic": "Hi", "variations": 99})


class TestFormatter(unittest.TestCase):
    def test_strip_markdown_to_plain(self) -> None:
        md = "# Title\n\nHello **world** with `code` and [link](https://example.com).\n\n* Item one\n```py\nx = 1\n```"
        plain = formatter.strip_markdown(md)
        self.assertNotIn("# ", plain)
        self.assertNotIn("**", plain)
        self.assertNotIn("```", plain)
        self.assertIn("Hello world with code and link (https://example.com).", plain)
        self.assertIn("- Item one", plain)
        self.assertIn("x = 1", plain)

    def test_markdown_with_metadata(self) -> None:
        out = formatter.format_output(
            "# Hello",
            "markdown",
            metadata={"provider": "gemini", "temperature": 0.7},
            include_metadata=True,
        )
        self.assertTrue(out.startswith("---\n"))
        self.assertIn("provider: gemini", out)
        self.assertIn("words: 2", out)

    def test_html_escapes_unsafe_markup(self) -> None:
        out = formatter.format_output(
            "# Safe Title\n\n<script>alert(1)</script> **bold**",
            "html",
            metadata={"template": "Blog"},
            include_metadata=True,
        )
        self.assertIn("<!DOCTYPE html>", out)
        self.assertIn("<h1>Safe Title</h1>", out)
        self.assertIn("<strong>bold</strong>", out)
        self.assertNotIn("<script>", out)
        self.assertIn("&lt;script&gt;", out)

    def test_json_output_wraps_text_and_parses_json_block(self) -> None:
        raw_out = formatter.format_output("Just a draft.", "json", metadata={"model": "test"})
        parsed = json.loads(raw_out)
        self.assertEqual(parsed["content"], "Just a draft.")
        self.assertEqual(parsed["metadata"]["model"], "test")
        self.assertEqual(parsed["stats"]["words"], 3)

        fenced_out = formatter.format_output('```json\n{"headline": "Hi"}\n```', "json")
        parsed_fenced = json.loads(fenced_out)
        self.assertEqual(parsed_fenced["content"], {"headline": "Hi"})


class TestProviders(unittest.TestCase):
    def test_build_gemini_payload(self) -> None:
        req = providers.GenerationRequest(
            provider="gemini",
            model="gemini-2.5-flash",
            system_prompt="Be concise",
            user_prompt="Hello",
            temperature=0.4,
            max_tokens=512,
            top_p=0.9,
            json_mode=True,
        )
        payload = providers.build_gemini_payload(req)
        self.assertEqual(payload["generationConfig"]["temperature"], 0.4)
        self.assertEqual(payload["generationConfig"]["topP"], 0.9)
        self.assertEqual(payload["generationConfig"]["responseMimeType"], "application/json")
        self.assertEqual(payload["systemInstruction"]["parts"][0]["text"], "Be concise")

    def test_build_openai_payload_standard_and_reasoning(self) -> None:
        std_req = providers.GenerationRequest(
            provider="openai",
            model="gpt-4o-mini",
            system_prompt="Sys",
            user_prompt="Usr",
            temperature=1.1,
            max_tokens=300,
        )
        std_payload = providers.build_openai_payload(std_req)
        self.assertEqual(std_payload["temperature"], 1.1)
        self.assertEqual(std_payload["max_tokens"], 300)

        reasoning_req = providers.GenerationRequest(
            provider="openai",
            model="o3-mini",
            system_prompt="Sys",
            user_prompt="Usr",
            temperature=0.2,
            max_tokens=300,
        )
        r_payload = providers.build_openai_payload(reasoning_req)
        self.assertNotIn("temperature", r_payload)
        self.assertEqual(r_payload["max_completion_tokens"], 300)

    def test_generate_text_missing_key_raises(self) -> None:
        with patch.dict(os.environ, {"GEMINI_API_KEY": "", "GOOGLE_API_KEY": ""}, clear=False):
            with self.assertRaises(providers.ProviderError):
                providers.generate_text("gemini", "sys", "usr", prefer_sdk=False)

    def test_gemini_rest_mock_uses_header_auth(self) -> None:
        fake_json = json.dumps(
            {
                "candidates": [
                    {
                        "content": {"parts": [{"text": "Hello from Gemini"}]},
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 3, "totalTokenCount": 8},
            }
        )
        captured = {}

        def fake_urlopen(req, timeout=60):
            captured["url"] = req.full_url
            captured["headers"] = {k.lower(): v for k, v in req.header_items()}
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeHTTPResponse(fake_json)

        with patch("providers.urllib.request.urlopen", side_effect=fake_urlopen):
            resp = providers.generate_text(
                "gemini",
                "sys",
                "usr",
                api_key="gem-secret-123",
                temperature=0.3,
                prefer_sdk=False,
            )

        self.assertEqual(resp.text, "Hello from Gemini")
        self.assertEqual(resp.usage["total_tokens"], 8)
        self.assertNotIn("gem-secret-123", captured["url"])
        self.assertEqual(captured["headers"]["x-goog-api-key"], "gem-secret-123")
        self.assertEqual(captured["body"]["generationConfig"]["temperature"], 0.3)

    def test_openai_rest_mock_and_error_handling(self) -> None:
        fake_json = json.dumps(
            {
                "model": "gpt-4o-mini",
                "choices": [{"message": {"content": "Hello from OpenAI"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
            }
        )
        with patch("providers.urllib.request.urlopen", return_value=_FakeHTTPResponse(fake_json)):
            resp = providers.generate_text(
                "openai",
                "sys",
                "usr",
                api_key="sk-test",
                temperature=0.8,
            )
        self.assertEqual(resp.text, "Hello from OpenAI")
        self.assertEqual(resp.usage["total_tokens"], 14)

        http_err = urllib.error.HTTPError(
            url="https://api.openai.com/v1/chat/completions",
            code=401,
            msg="Unauthorized",
            hdrs=MagicMock(),
            fp=io.BytesIO(b'{"error": {"message": "Incorrect API key"}}'),
        )
        with patch("providers.urllib.request.urlopen", side_effect=http_err):
            with self.assertRaises(providers.ProviderError) as ctx:
                providers.generate_text("openai", "sys", "usr", api_key="bad-key")
        self.assertIn("401", str(ctx.exception))
        self.assertIn("Incorrect API key", str(ctx.exception))


class TestHistory(unittest.TestCase):
    def test_save_load_delete_clear(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hist_path = Path(tmp) / "history.json"
            first = history.save_entry(
                template_key="blog",
                template_name="Blog Writing",
                provider="gemini",
                model="gemini-2.5-flash",
                temperature=0.8,
                output_format="markdown",
                raw_content="First draft",
                formatted_content="First draft",
                inputs={"topic": "Topic One"},
                path=hist_path,
            )
            second = history.save_entry(
                template_key="email",
                template_name="Email Drafting",
                provider="openai",
                model="gpt-4o-mini",
                temperature=0.5,
                output_format="plain",
                raw_content="Second draft",
                formatted_content="Second draft",
                inputs={"goal": "Goal Two"},
                path=hist_path,
            )
            entries = history.load_history(hist_path)
            self.assertEqual([e.id for e in entries], [second.id, first.id])
            self.assertTrue(history.delete_entry(first.id, hist_path))
            self.assertEqual(len(history.load_history(hist_path)), 1)
            history.clear_history(hist_path)
            self.assertEqual(history.load_history(hist_path), [])


class TestCLIAndSyntax(unittest.TestCase):
    def test_cli_list_templates(self) -> None:
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            code = cli.main(["--list-templates"])
        self.assertEqual(code, 0)
        output = buf.getvalue()
        for key in ("blog", "email", "code", "social"):
            self.assertIn(key, output)

    def test_cli_dry_run_with_code_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code_file = Path(tmp) / "sample.py"
            code_file.write_text("print('hello')\n", encoding="utf-8")
            buf = io.StringIO()
            with patch("sys.stdout", buf):
                code = cli.main(
                    [
                        "--template",
                        "code",
                        "--code-file",
                        str(code_file),
                        "--temperature",
                        "0.1",
                        "--format",
                        "json",
                        "--dry-run",
                    ]
                )
        self.assertEqual(code, 0)
        output = buf.getvalue()
        self.assertIn("temp=0.1", output)
        self.assertIn("print('hello')", output)
        self.assertIn("valid JSON object", output)

    def test_cli_generates_and_saves_output_file(self) -> None:
        fake_resp = providers.GenerationResponse(
            text="Hi team, let's meet tomorrow.",
            provider="openai",
            model="gpt-4o-mini",
            temperature=0.5,
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "draft.json"
            with patch("cli.generate_text", return_value=fake_resp):
                code = cli.main(
                    [
                        "--provider",
                        "openai",
                        "--template",
                        "email",
                        "--set",
                        "goal=Team sync",
                        "--format",
                        "json",
                        "--include-metadata",
                        "--output",
                        str(out_file),
                    ]
                )
            self.assertEqual(code, 0)
            saved = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(saved["content"], "Hi team, let's meet tomorrow.")
            self.assertEqual(saved["metadata"]["provider"], "openai")

    def test_all_python_files_compile(self) -> None:
        for py_file in ROOT_DIR.glob("*.py"):
            py_compile.compile(str(py_file), doraise=True)


if __name__ == "__main__":
    unittest.main()

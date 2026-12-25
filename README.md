# ✍️ AI Writing Assistant

A Python application powered by the **Google Gemini** or **OpenAI** API with curated prompt templates for **blog writing**, **email drafting**, **code explanation**, and **social media posts**, plus **temperature controls**, **multi-format output**, **export**, and **draft history**.

Includes both a **Streamlit web UI** (`app.py`) and a **terminal CLI** (`cli.py`).

## Project Structure

- [app.py](app.py) — Streamlit web interface with sidebar controls, prompt preview, live re-formatting, metrics, downloads, and history.
- [cli.py](cli.py) — Command-line interface supporting interactive prompts, scriptable flags, `--code-file`, `--output`, and `--dry-run`.
- [templates.py](templates.py) — Structured prompt templates for `blog`, `email`, `code`, and `social` with field validation and recommended temperatures.
- [providers.py](providers.py) — Unified Gemini (`google-genai` SDK with REST fallback) and OpenAI (REST, supports `OPENAI_BASE_URL` for compatible servers) client.
- [formatter.py](formatter.py) — Output formatter for **Markdown**, **Plain Text**, **HTML**, and **JSON**, plus readability stats and file export.
- [config.py](config.py) — Stdlib `.env` loader, provider/model defaults, and temperature presets/validation.
- [history.py](history.py) — Local JSON history store (`.writing_history.json`).
- [tests/test_assistant.py](tests/test_assistant.py) — Automated `unittest` suite covering templates, formatting, providers, history, and CLI.

## Setup

1. **Install dependencies** (already optional for the CLI if using REST):
   ```powershell
   pip install -r requirements.txt
   ```
2. **Configure API keys** by copying `.env.example` to `.env`:
   ```powershell
   Copy-Item .env.example .env
   ```
   Set `GEMINI_API_KEY` and/or `OPENAI_API_KEY`. You can also paste a session-only API key directly in the Streamlit sidebar.

## Usage

### 1. Streamlit Web UI
```powershell
streamlit run app.py
```
- Switch between **Google Gemini** and **OpenAI** (or enter a custom model ID).
- Adjust **temperature** (`0.0`–`2.0`) with the slider or presets (`Precise 0.2`, `Balanced 0.6`, `Expressive 0.9`, `Creative 1.2`).
- Pick an **output format** (`Markdown`, `Plain Text`, `HTML`, `JSON`) — you can switch formats *after* generation without making another API call.
- Expand **Preview Prompt** to inspect the exact system instruction and user prompt before generating.
- Download the formatted result or save it to local history.

### 2. Command-Line Interface (CLI)
List templates and their field names:
```powershell
python cli.py --list-templates
```

Preview a prompt without calling an API (`--dry-run`):
```powershell
python cli.py --template blog --set "topic=Async Python for Beginners" --set "seo_keywords=python asyncio" --dry-run
```

Generate a code explanation from a file at low temperature:
```powershell
python cli.py --provider gemini --template code --code-file app.py --temperature 0.2 --format markdown --output explanation.md
```

Draft social posts as JSON with OpenAI:
```powershell
python cli.py --provider openai --template social --set "platform=LinkedIn" --set "topic=Launching our open-source CLI" --temperature 1.0 --format json --include-metadata
```

Run interactively with no flags:
```powershell
python cli.py
```

## Temperature Guide

| Preset | Value | Best For |
| --- | --- | --- |
| Precise | `0.2` | Code explanations, technical accuracy, deterministic reviews |
| Balanced | `0.6` | Emails, summaries, professional drafts |
| Expressive | `0.9` | Blog articles, storytelling, varied phrasing |
| Creative | `1.2` | Social media hooks, brainstorming, multiple bold angles |

> Note: OpenAI reasoning models (such as `o1`, `o3`, `o4` variants) reject custom `temperature` values; the client automatically omits `temperature` and uses `max_completion_tokens` for those models.

## Running Tests

```powershell
python -m unittest discover -s tests -v
```

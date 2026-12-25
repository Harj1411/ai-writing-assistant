# ✍️ AI Writing Assistant

[![Live App](https://img.shields.io/badge/Live%20App-Try%20It%20Now-FF4B4B?logo=streamlit&logoColor=white)](https://aiwritingassistencee.streamlit.app/)
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=Harj1411/ai-writing-assistant&branch=main&mainModule=app.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Live Demo:** https://aiwritingassistencee.streamlit.app/ — open it in any browser and enter your Gemini or OpenAI API key in the sidebar (session-only).

A public, open-source Python application powered by the **Google Gemini** or **OpenAI** API with curated prompt templates for **blog writing**, **email drafting**, **code explanation**, and **social media posts**, plus **temperature controls**, **multi-format output**, **export**, and **draft history**.

Includes both a **Streamlit web UI** (`app.py`) and a **terminal CLI** (`cli.py`).

## 🚀 Make It Live for Anyone (1-Click Free Deploy)

Anyone can already view, clone, or fork this **public** repository. To share a live browser link that anyone can use without installing Python:

1. Open [Streamlit Community Cloud Deploy](https://share.streamlit.io/deploy?repository=Harj1411/ai-writing-assistant&branch=main&mainModule=app.py) (or click the **Open in Streamlit** badge above).
2. Sign in with GitHub and confirm:
   - **Repository:** `Harj1411/ai-writing-assistant`
   - **Branch:** `main`
   - **Main file path:** `app.py`
3. Click **Deploy**.
4. *(Recommended for public apps)* Leave Secrets empty so each visitor enters their **own** API key in the sidebar (session-only, never stored on disk).
   - If you want a shared demo key instead, add `GEMINI_API_KEY = "..."` or `OPENAI_API_KEY = "..."` in **App Settings → Secrets** — note that anyone visiting a public app can use that key's quota.
5. Share the resulting `https://<your-app>.streamlit.app` link (and optionally set it as the GitHub repository's **Website** URL).

## Project Structure

- [app.py](app.py) — Streamlit web interface with sidebar controls, prompt preview, live re-formatting, metrics, downloads, and history.
- [cli.py](cli.py) — Command-line interface supporting interactive prompts, scriptable flags, `--code-file`, `--output`, and `--dry-run`.
- [templates.py](templates.py) — Structured prompt templates for `blog`, `email`, `code`, and `social` with field validation and recommended temperatures.
- [providers.py](providers.py) — Unified Gemini (`google-genai` SDK with REST fallback) and OpenAI (REST, supports `OPENAI_BASE_URL` for compatible servers) client.
- [formatter.py](formatter.py) — Output formatter for **Markdown**, **Plain Text**, **HTML**, and **JSON**, plus readability stats and file export.
- [config.py](config.py) — Stdlib `.env` loader, Streamlit Cloud secrets support, provider/model defaults (`gemini-3.5-flash-lite` / `gpt-4o-mini`), and temperature presets/validation.
- [history.py](history.py) — Local JSON history store (`.writing_history.json`).
- [.streamlit/config.toml](.streamlit/config.toml) — Headless deployment configuration for Streamlit.
- [tests/test_assistant.py](tests/test_assistant.py) — Automated `unittest` suite covering templates, formatting, providers, history, and CLI.

## Local Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Harj1411/ai-writing-assistant.git
   cd ai-writing-assistant
   ```
2. **Install dependencies** (optional for the CLI if using REST):
   ```bash
   pip install -r requirements.txt
   ```
3. **Configure API keys** by copying `.env.example` to `.env`:
   - PowerShell: `Copy-Item .env.example .env`
   - macOS/Linux: `cp .env.example .env`

   Set `GEMINI_API_KEY` (default model: `gemini-3.5-flash-lite`) and/or `OPENAI_API_KEY` (default model: `gpt-4o-mini`). You can also paste a session-only API key directly in the Streamlit sidebar.

> **Security:** Never commit `.env` or real API keys to GitHub. Both `.env` and `.writing_history.json` are excluded by [.gitignore](.gitignore).

## Usage

### 1. Streamlit Web UI
```bash
streamlit run app.py
```
- Switch between **Google Gemini** and **OpenAI** (or enter a custom model ID).
- Adjust **temperature** (`0.0`–`2.0`) with the slider or presets (`Precise 0.2`, `Balanced 0.6`, `Expressive 0.9`, `Creative 1.2`).
- Pick an **output format** (`Markdown`, `Plain Text`, `HTML`, `JSON`) — you can switch formats *after* generation without making another API call.
- Expand **Preview Prompt** to inspect the exact system instruction and user prompt before generating.
- Download the formatted result or save it to local history.

### 2. Command-Line Interface (CLI)
List templates and their field names:
```bash
python cli.py --list-templates
```

Preview a prompt without calling an API (`--dry-run`):
```bash
python cli.py --template blog --set "topic=Async Python for Beginners" --set "seo_keywords=python asyncio" --dry-run
```

Generate a code explanation from a file at low temperature:
```bash
python cli.py --provider gemini --template code --code-file app.py --temperature 0.2 --format markdown --output explanation.md
```

Draft social posts as JSON with OpenAI:
```bash
python cli.py --provider openai --template social --set "platform=LinkedIn" --set "topic=Launching our open-source CLI" --temperature 1.0 --format json --include-metadata
```

Run interactively with no flags:
```bash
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

```bash
python -m unittest discover -s tests -v
```

## License

Released under the [MIT License](LICENSE).

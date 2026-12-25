"""Streamlit web UI for the AI Writing Assistant.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from config import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    MODEL_PRESETS,
    PROVIDER_GEMINI,
    PROVIDER_LABELS,
    PROVIDER_OPENAI,
    SUPPORTED_PROVIDERS,
    TEMPERATURE_MAX,
    TEMPERATURE_MIN,
    TEMPERATURE_PRESETS,
    describe_temperature,
    get_api_key,
    get_default_model,
    get_default_provider,
    load_dotenv_file,
)
from formatter import (
    FORMAT_EXTENSIONS,
    FORMAT_HTML,
    FORMAT_JSON,
    FORMAT_LABELS,
    FORMAT_MARKDOWN,
    FORMAT_MIME_TYPES,
    FORMAT_PLAIN,
    SUPPORTED_FORMATS,
    compute_stats,
    format_output,
    get_format_instruction,
    markdown_to_html_fragment,
)
from history import clear_history, delete_entry, load_history, save_entry
from providers import ProviderError, _model_disallows_temperature, generate_text
from templates import PromptTemplate, list_templates

load_dotenv_file()


def _init_session_state() -> None:
    if "temperature" not in st.session_state:
        st.session_state.temperature = DEFAULT_TEMPERATURE
    if "output_format" not in st.session_state:
        st.session_state.output_format = FORMAT_MARKDOWN
    if "last_result" not in st.session_state:
        st.session_state.last_result = None
    if "provider" not in st.session_state:
        st.session_state.provider = get_default_provider()
    if "active_template" not in st.session_state:
        st.session_state.active_template = "blog"


def _apply_recommended(temperature: float, output_format: str) -> None:
    st.session_state.temperature = temperature
    st.session_state.output_format = output_format


def _load_history_entry(entry) -> None:
    st.session_state.last_result = {
        "template_key": entry.template_key,
        "template_name": entry.template_name,
        "provider": entry.provider,
        "model": entry.model,
        "temperature": entry.temperature,
        "raw_text": entry.raw_content,
        "usage": {},
        "finish_reason": None,
        "inputs": entry.inputs,
        "created_at": entry.created_at,
    }
    st.session_state.output_format = entry.output_format


def _render_sidebar() -> dict:
    with st.sidebar:
        st.header("⚙️ Model Settings")

        provider = st.selectbox(
            "API Provider",
            options=list(SUPPORTED_PROVIDERS),
            format_func=lambda p: PROVIDER_LABELS[p],
            key="provider",
        )

        presets = MODEL_PRESETS[provider]
        default_model = get_default_model(provider)
        preset_options = presets if default_model in presets else [default_model, *presets]
        model_choice = st.selectbox(
            "Model",
            options=[*preset_options, "Custom..."],
            index=preset_options.index(default_model),
        )
        if model_choice == "Custom...":
            model = st.text_input("Custom Model ID", value=default_model).strip() or default_model
        else:
            model = model_choice

        load_dotenv_file()
        env_key_name = "GEMINI_API_KEY" if provider == PROVIDER_GEMINI else "OPENAI_API_KEY"
        key_portal_url = (
            "https://aistudio.google.com/apikey"
            if provider == PROVIDER_GEMINI
            else "https://platform.openai.com/api-keys"
        )
        has_env_key = bool(get_api_key(provider))

        override_key = st.text_input(
            f"{PROVIDER_LABELS[provider]} API Key",
            type="password",
            placeholder="Paste your key here (session-only)",
            help=f"Optional override for {env_key_name}. Stored only in this browser session — never written to disk.",
        )

        if override_key.strip():
            st.success(f"Using `{PROVIDER_LABELS[provider]}` API key entered for this session.", icon="✅")
        elif has_env_key:
            st.success(f"`{env_key_name}` loaded from env/.env.", icon="✅")
        else:
            st.warning(f"No `{env_key_name}` found in env/.env.", icon="⚠️")
            st.caption(
                f"Add `{env_key_name}=your_key` to `.env` (then click anywhere to reload) "
                f"or paste it above. [Get a key]({key_portal_url})"
            )

        st.divider()
        st.subheader("🌡️ Temperature Control")

        preset_cols = st.columns(2)
        for idx, preset in enumerate(TEMPERATURE_PRESETS):
            with preset_cols[idx % 2]:
                if st.button(
                    f"{preset.label} ({preset.value})",
                    key=f"temp_preset_{preset.label}",
                    help=preset.description,
                ):
                    st.session_state.temperature = preset.value

        temperature = st.slider(
            "Temperature",
            min_value=TEMPERATURE_MIN,
            max_value=TEMPERATURE_MAX,
            step=0.05,
            key="temperature",
        )
        st.caption(describe_temperature(temperature))

        if provider == PROVIDER_OPENAI and _model_disallows_temperature(model):
            st.info(
                f"`{model}` is a reasoning model that ignores custom `temperature` values; the API request will omit it."
            )

        st.divider()
        st.subheader("📄 Output Formatting")
        output_format = st.selectbox(
            "Format",
            options=list(SUPPORTED_FORMATS),
            format_func=lambda f: FORMAT_LABELS[f],
            key="output_format",
        )
        include_metadata = st.checkbox(
            "Include metadata header",
            value=False,
            help="Adds provider, model, temperature, timestamp, and word count metadata.",
        )

        with st.expander("Advanced Parameters"):
            max_tokens = st.number_input(
                "Max output tokens",
                min_value=128,
                max_value=8192,
                value=DEFAULT_MAX_TOKENS,
                step=128,
            )
            use_top_p = st.checkbox("Set custom top_p", value=False)
            top_p = (
                st.slider("top_p", min_value=0.05, max_value=1.0, value=DEFAULT_TOP_P, step=0.05)
                if use_top_p
                else None
            )

        st.divider()
        _render_history_sidebar()

    return {
        "provider": provider,
        "model": model,
        "api_key": override_key.strip() or None,
        "temperature": temperature,
        "output_format": output_format,
        "include_metadata": include_metadata,
        "max_tokens": int(max_tokens),
        "top_p": top_p,
    }


def _render_history_sidebar() -> None:
    st.subheader("🕒 Saved History")
    entries = load_history()
    if not entries:
        st.caption("No saved drafts yet.")
        return

    for entry in entries[:10]:
        label = f"{entry.template_name} · {entry.summary[:28]}"
        with st.expander(label):
            st.caption(f"{entry.provider} / `{entry.model}` · temp `{entry.temperature}` · `{entry.output_format}`")
            st.caption(entry.created_at)
            col1, col2 = st.columns(2)
            with col1:
                st.button(
                    "Load",
                    key=f"load_{entry.id}",
                    on_click=_load_history_entry,
                    args=(entry,),
                )
            with col2:
                if st.button("Delete", key=f"del_{entry.id}"):
                    delete_entry(entry.id)
                    st.rerun()

    if st.button("Clear All History", key="clear_history_btn"):
        clear_history()
        st.rerun()


def _render_template_fields(template: PromptTemplate) -> dict:
    values: dict = {}
    for fld in template.fields:
        widget_key = f"{template.key}_{fld.name}"
        if fld.kind == "text":
            values[fld.name] = st.text_input(
                fld.label + (" *" if fld.required else ""),
                value=str(fld.default),
                placeholder=fld.placeholder,
                help=fld.help_text or None,
                key=widget_key,
            )
        elif fld.kind == "textarea":
            height = 220 if fld.name == "code" else 110
            values[fld.name] = st.text_area(
                fld.label + (" *" if fld.required else ""),
                value=str(fld.default),
                placeholder=fld.placeholder,
                height=height,
                help=fld.help_text or None,
                key=widget_key,
            )
        elif fld.kind == "select":
            default_idx = fld.options.index(fld.default) if fld.default in fld.options else 0
            values[fld.name] = st.selectbox(
                fld.label,
                options=list(fld.options),
                index=default_idx,
                key=widget_key,
            )
        elif fld.kind == "number":
            values[fld.name] = st.number_input(
                fld.label,
                min_value=fld.min_value,
                max_value=fld.max_value,
                value=int(fld.default),
                key=widget_key,
            )
        elif fld.kind == "checkbox":
            values[fld.name] = st.checkbox(
                fld.label,
                value=bool(fld.default),
                key=widget_key,
            )
    return values


def _render_output_panel(result: dict, output_format: str, include_metadata: bool) -> None:
    st.divider()
    st.subheader(f"✨ Generated Output — {result['template_name']}")

    metadata = {
        "template": result["template_name"],
        "provider": result["provider"],
        "model": result["model"],
        "temperature": result["temperature"],
        "format": output_format,
    }
    if result.get("created_at"):
        metadata["generated_at"] = result["created_at"]

    formatted = format_output(
        result["raw_text"],
        output_format,
        metadata=metadata,
        include_metadata=include_metadata,
    )
    stats = compute_stats(result["raw_text"])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Words", stats.words)
    m2.metric("Characters", stats.characters)
    m3.metric("Read Time", f"{stats.reading_time_minutes} min")
    total_tokens = (result.get("usage") or {}).get("total_tokens")
    m4.metric("Total Tokens", total_tokens if total_tokens is not None else "—")

    preview_tab, raw_tab = st.tabs(["Formatted Preview", "Formatted Source"])
    with preview_tab:
        if output_format == FORMAT_MARKDOWN:
            st.markdown(formatted)
        elif output_format == FORMAT_PLAIN:
            st.text_area("Plain Text Output", value=formatted, height=340, label_visibility="collapsed")
        elif output_format == FORMAT_HTML:
            st.caption("Rendered preview (HTML source is in the Formatted Source tab):")
            st.markdown(markdown_to_html_fragment(result["raw_text"]), unsafe_allow_html=True)
        elif output_format == FORMAT_JSON:
            st.code(formatted, language="json")

    with raw_tab:
        lang = {
            FORMAT_MARKDOWN: "markdown",
            FORMAT_PLAIN: "text",
            FORMAT_HTML: "html",
            FORMAT_JSON: "json",
        }[output_format]
        st.code(formatted, language=lang)

    ext = FORMAT_EXTENSIONS[output_format]
    mime = FORMAT_MIME_TYPES[output_format]
    filename = f"{result['template_key']}_draft{ext}"

    btn_col1, btn_col2 = st.columns([1, 1])
    with btn_col1:
        st.download_button(
            label=f"⬇️ Download {filename}",
            data=formatted,
            file_name=filename,
            mime=mime,
        )
    with btn_col2:
        if st.button("💾 Save to History", key="save_current_draft"):
            save_entry(
                template_key=result["template_key"],
                template_name=result["template_name"],
                provider=result["provider"],
                model=result["model"],
                temperature=result["temperature"],
                output_format=output_format,
                raw_content=result["raw_text"],
                formatted_content=formatted,
                inputs=result["inputs"],
            )
            st.success("Saved to local history.")
            st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="AI Writing Assistant",
        page_icon="✍️",
        layout="wide",
    )
    _init_session_state()

    settings = _render_sidebar()

    st.title("✍️ AI Writing Assistant")
    st.caption("Generate blogs, emails, code explanations, and social media posts with OpenAI or Google Gemini.")

    templates = list_templates()
    tabs = st.tabs([f"{t.icon} {t.name}" for t in templates])

    for tab, template in zip(tabs, templates):
        with tab:
            st.markdown(f"**{template.description}**")
            rec_col1, rec_col2 = st.columns([3, 1])
            with rec_col1:
                st.caption(
                    f"Recommended: temperature `{template.recommended_temperature}` · format `{FORMAT_LABELS[template.default_format]}`"
                )
            with rec_col2:
                st.button(
                    "Apply recommended",
                    key=f"rec_{template.key}",
                    on_click=_apply_recommended,
                    args=(template.recommended_temperature, template.default_format),
                )

            field_values = _render_template_fields(template)

            prompt_preview = None
            prompt_error = None
            try:
                sys_prompt, user_prompt = template.build_prompt(field_values)
                format_hint = get_format_instruction(settings["output_format"])
                prompt_preview = (f"{sys_prompt}\n\n{format_hint}", user_prompt)
            except ValueError as exc:
                prompt_error = str(exc)

            with st.expander("Preview Prompt"):
                if prompt_preview:
                    st.markdown("**System Instruction**")
                    st.code(prompt_preview[0], language="text")
                    st.markdown("**User Prompt**")
                    st.code(prompt_preview[1], language="text")
                else:
                    st.info(prompt_error or "Fill in the required fields to preview the prompt.")

            if st.button(f"Generate {template.name}", type="primary", key=f"gen_{template.key}"):
                if prompt_error or prompt_preview is None:
                    st.error(prompt_error or "Please complete all required fields.")
                else:
                    with st.spinner(
                        f"Generating with {PROVIDER_LABELS[settings['provider']]} ({settings['model']})..."
                    ):
                        try:
                            response = generate_text(
                                provider=settings["provider"],
                                model=settings["model"],
                                api_key=settings["api_key"],
                                system_prompt=prompt_preview[0],
                                user_prompt=prompt_preview[1],
                                temperature=settings["temperature"],
                                max_tokens=settings["max_tokens"],
                                top_p=settings["top_p"],
                                json_mode=(settings["output_format"] == FORMAT_JSON),
                            )
                            st.session_state.last_result = {
                                "template_key": template.key,
                                "template_name": template.name,
                                "provider": response.provider,
                                "model": response.model,
                                "temperature": response.temperature,
                                "raw_text": response.text,
                                "usage": response.usage,
                                "finish_reason": response.finish_reason,
                                "inputs": field_values,
                                "created_at": "",
                            }
                        except (ProviderError, ValueError) as exc:
                            st.error(str(exc))

    if st.session_state.last_result is not None:
        _render_output_panel(
            st.session_state.last_result,
            settings["output_format"],
            settings["include_metadata"],
        )


if __name__ == "__main__":
    main()

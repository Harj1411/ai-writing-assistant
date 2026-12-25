"""Command-line interface for the AI Writing Assistant."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import (
    DEFAULT_MAX_TOKENS,
    SUPPORTED_PROVIDERS,
    TEMPERATURE_MAX,
    TEMPERATURE_MIN,
    describe_temperature,
    get_default_model,
    get_default_provider,
    load_dotenv_file,
    validate_temperature,
    validate_top_p,
)
from formatter import (
    FORMAT_JSON,
    SUPPORTED_FORMATS,
    compute_stats,
    format_output,
    get_format_instruction,
    save_output,
    validate_format,
)
from history import save_entry
from providers import ProviderError, generate_text
from templates import PromptTemplate, get_template, list_templates


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="writing-assistant",
        description="AI Writing Assistant using Google Gemini or OpenAI APIs.",
    )
    parser.add_argument(
        "--list-templates",
        action="store_true",
        help="List all available prompt templates and their fields, then exit.",
    )
    parser.add_argument(
        "-t",
        "--template",
        choices=[t.key for t in list_templates()],
        help="Prompt template to use (blog, email, code, social).",
    )
    parser.add_argument(
        "-p",
        "--provider",
        choices=list(SUPPORTED_PROVIDERS),
        default=None,
        help="LLM provider (gemini or openai). Defaults to env or available API key.",
    )
    parser.add_argument(
        "-m",
        "--model",
        default=None,
        help="Model ID override (e.g., gemini-3.5-flash-lite, gpt-4o-mini).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help=f"Sampling temperature between {TEMPERATURE_MIN} and {TEMPERATURE_MAX}. Defaults to template recommendation.",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=None,
        help="Optional nucleus sampling top_p value in (0.0, 1.0].",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"Maximum output tokens (default: {DEFAULT_MAX_TOKENS}).",
    )
    parser.add_argument(
        "-f",
        "--format",
        dest="output_format",
        choices=list(SUPPORTED_FORMATS),
        default=None,
        help="Output format (markdown, plain, html, json). Defaults to template default.",
    )
    parser.add_argument(
        "--include-metadata",
        action="store_true",
        help="Include provider/model/temperature/word-count metadata in the formatted output.",
    )
    parser.add_argument(
        "--set",
        dest="kv_pairs",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Set a template field value (repeatable).",
    )
    parser.add_argument(
        "--code-file",
        default=None,
        help="Read code snippet from a file (convenience shortcut for --template code).",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Save formatted output to the specified file path.",
    )
    parser.add_argument(
        "--save-history",
        action="store_true",
        help="Append the generated output to local history.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the rendered system & user prompts without calling the API.",
    )
    parser.add_argument(
        "--no-sdk",
        action="store_true",
        help="Force raw REST HTTP calls instead of the google-genai SDK.",
    )
    return parser


def _print_templates() -> None:
    for tpl in list_templates():
        print(f"{tpl.icon} {tpl.key} — {tpl.name}")
        print(f"   {tpl.description}")
        print(f"   Recommended temp: {tpl.recommended_temperature} | Default format: {tpl.default_format}")
        fields_desc = ", ".join(
            f"{f.name}{'*' if f.required else ''}" for f in tpl.fields
        )
        print(f"   Fields (* = required): {fields_desc}\n")


def _parse_kv_pairs(pairs: List[str]) -> Dict[str, Any]:
    values: Dict[str, Any] = {}
    for item in pairs:
        if "=" not in item:
            raise ValueError(f"Invalid --set argument {item!r}. Expected KEY=VALUE.")
        key, raw_val = item.split("=", 1)
        key = key.strip()
        if raw_val.lower() in ("true", "yes", "1"):
            values[key] = True
        elif raw_val.lower() in ("false", "no", "0"):
            values[key] = False
        else:
            values[key] = raw_val
    return values


def _prompt_interactive_template() -> PromptTemplate:
    templates = list_templates()
    print("\nChoose a writing template:")
    for idx, tpl in enumerate(templates, start=1):
        print(f"  {idx}. {tpl.icon} {tpl.name} ({tpl.key}) — {tpl.description}")
    while True:
        raw = input(f"Select [1-{len(templates)}]: ").strip().lower()
        if raw.isdigit():
            pos = int(raw)
            if 1 <= pos <= len(templates):
                return templates[pos - 1]
        for tpl in templates:
            if raw == tpl.key:
                return tpl
        print("Invalid selection. Try a number or template key.")


def _prompt_interactive_fields(template: PromptTemplate, preset_values: Dict[str, Any]) -> Dict[str, Any]:
    values = dict(preset_values)
    print(f"\n--- {template.name} ---")
    for fld in template.fields:
        if fld.name in values:
            continue
        req = " (required)" if fld.required else ""
        if fld.kind == "select":
            print(f"\n{fld.label}{req}:")
            for idx, opt in enumerate(fld.options, start=1):
                mark = " (default)" if opt == fld.default else ""
                print(f"  {idx}. {opt}{mark}")
            ans = input("Choose number or leave blank for default: ").strip()
            if ans.isdigit() and 1 <= int(ans) <= len(fld.options):
                values[fld.name] = fld.options[int(ans) - 1]
            elif ans:
                values[fld.name] = ans
            else:
                values[fld.name] = fld.default
        elif fld.kind == "checkbox":
            default_hint = "Y/n" if fld.default else "y/N"
            ans = input(f"{fld.label} [{default_hint}]: ").strip().lower()
            if ans in ("y", "yes", "true", "1"):
                values[fld.name] = True
            elif ans in ("n", "no", "false", "0"):
                values[fld.name] = False
            else:
                values[fld.name] = bool(fld.default)
        elif fld.kind == "textarea":
            hint = f" ({fld.placeholder})" if fld.placeholder else ""
            print(f"{fld.label}{req}{hint} — enter a blank line with '.' alone to finish:")
            lines: List[str] = []
            while True:
                line = input()
                if line == ".":
                    break
                lines.append(line)
            values[fld.name] = "\n".join(lines).strip()
        else:
            default_text = f" [{fld.default}]" if fld.default != "" else ""
            ans = input(f"{fld.label}{req}{default_text}: ").strip()
            values[fld.name] = ans if ans != "" else fld.default
    return values


def main(argv: Optional[List[str]] = None) -> int:
    load_dotenv_file()
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_templates:
        _print_templates()
        return 0

    interactive = args.template is None
    try:
        template = _prompt_interactive_template() if interactive else get_template(args.template)
        values = _parse_kv_pairs(args.kv_pairs)
        if args.code_file:
            code_path = Path(args.code_file)
            if not code_path.is_file():
                raise ValueError(f"Code file not found: {code_path}")
            values["code"] = code_path.read_text(encoding="utf-8")

        if interactive:
            values = _prompt_interactive_fields(template, values)

        provider = (args.provider or get_default_provider()).strip().lower()
        model = (args.model or get_default_model(provider)).strip()
        temperature = validate_temperature(
            template.recommended_temperature if args.temperature is None else args.temperature
        )
        top_p = validate_top_p(args.top_p)
        output_format = validate_format(args.output_format or template.default_format)

        sys_prompt, user_prompt = template.build_prompt(values)
        full_system_prompt = f"{sys_prompt}\n\n{get_format_instruction(output_format)}"
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        print(f"=== DRY RUN ({template.key} | {provider}/{model} | temp={temperature} | format={output_format}) ===")
        print(f"Temperature guide: {describe_temperature(temperature)}\n")
        print("--- SYSTEM PROMPT ---")
        print(full_system_prompt)
        print("\n--- USER PROMPT ---")
        print(user_prompt)
        return 0

    try:
        response = generate_text(
            provider=provider,
            model=model,
            system_prompt=full_system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=args.max_tokens,
            top_p=top_p,
            json_mode=(output_format == FORMAT_JSON),
            prefer_sdk=not args.no_sdk,
        )
    except (ProviderError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    metadata = {
        "template": template.name,
        "provider": response.provider,
        "model": response.model,
        "temperature": response.temperature,
        "format": output_format,
    }
    formatted = format_output(
        response.text,
        output_format,
        metadata=metadata,
        include_metadata=args.include_metadata,
    )

    if args.output:
        saved_path = save_output(formatted, args.output)
        stats = compute_stats(response.text)
        print(f"Saved {stats.words} words to {saved_path}")
    else:
        print(formatted)

    if args.save_history:
        save_entry(
            template_key=template.key,
            template_name=template.name,
            provider=response.provider,
            model=response.model,
            temperature=response.temperature,
            output_format=output_format,
            raw_content=response.text,
            formatted_content=formatted,
            inputs=values,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

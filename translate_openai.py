#!/usr/bin/env python3
"""
Translate text files from a source folder into Vietnamese and English.

Setup:
    setx OPENAI_API_KEY "your_api_key_here"

Usage:
    python translate_openai.py
    python translate_openai.py --source source_texts --vi-dir vi --en-dir en
    python translate_openai.py --model gpt-5.2 --overwrite
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


API_URL = "https://api.openai.com/v1/responses"
DEFAULT_MODEL = "gpt-5.2"
DEFAULT_SOURCE_DIR = "source"
DEFAULT_VI_DIR = "vietnamese"
DEFAULT_EN_DIR = "english"
SUPPORTED_EXTENSIONS = {
    ".txt",
    ".md",
    ".markdown",
    ".csv",
    ".json",
    ".html",
    ".htm",
    ".xml",
    ".yaml",
    ".yml",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Translate files from a source folder to Vietnamese and English using the OpenAI API."
    )
    parser.add_argument("--source", default=DEFAULT_SOURCE_DIR, help="Folder containing source text files.")
    parser.add_argument("--vi-dir", default=DEFAULT_VI_DIR, help="Folder for Vietnamese translations.")
    parser.add_argument("--en-dir", default=DEFAULT_EN_DIR, help="Folder for English translations.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="OpenAI model to use.")
    parser.add_argument("--overwrite", action="store_true", help="Rewrite translated files if they already exist.")
    parser.add_argument(
        "--extensions",
        nargs="*",
        default=sorted(SUPPORTED_EXTENSIONS),
        help="File extensions to translate. Example: --extensions .txt .md",
    )
    return parser.parse_args()


def collect_files(source_dir: Path, extensions: set[str]) -> list[Path]:
    if not source_dir.exists():
        source_dir.mkdir(parents=True)
        print(f"Created source folder: {source_dir}")
        print("Add text files there, then run this script again.")
        return []

    files = [
        path
        for path in source_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in extensions
    ]
    return sorted(files)


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="utf-8-sig")


def build_prompt(text: str, target_language: str) -> str:
    return (
        f"Translate the following content to {target_language}.\n"
        "Keep the original meaning, formatting, Markdown, HTML tags, JSON keys, placeholders, "
        "numbers, URLs, code blocks, and line breaks as much as possible. "
        "Return only the translated content, without explanations.\n\n"
        "Content:\n"
        f"{text}"
    )


def extract_output_text(response_payload: dict) -> str:
    output_text = response_payload.get("output_text")
    if isinstance(output_text, str):
        return output_text.strip()

    parts: list[str] = []
    for item in response_payload.get("output", []):
        for content in item.get("content", []):
            text = content.get("text")
            if isinstance(text, str):
                parts.append(text)

    if parts:
        return "\n".join(parts).strip()

    raise RuntimeError("OpenAI response did not contain translated text.")


def translate_text(api_key: str, model: str, text: str, target_language: str, retries: int = 3) -> str:
    request_body = {
        "model": model,
        "input": build_prompt(text, target_language),
    }
    request_data = json.dumps(request_body).encode("utf-8")

    for attempt in range(1, retries + 1):
        request = urllib.request.Request(
            API_URL,
            data=request_data,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                payload = json.loads(response.read().decode("utf-8"))
                return extract_output_text(payload)
        except urllib.error.HTTPError as error:
            error_body = error.read().decode("utf-8", errors="replace")
            if error.code in {429, 500, 502, 503, 504} and attempt < retries:
                time.sleep(2 * attempt)
                continue
            raise RuntimeError(f"OpenAI API error {error.code}: {error_body}") from error
        except urllib.error.URLError as error:
            if attempt < retries:
                time.sleep(2 * attempt)
                continue
            raise RuntimeError(f"Network error while calling OpenAI API: {error}") from error

    raise RuntimeError("Translation failed after retries.")


def translate_file(
    api_key: str,
    model: str,
    source_file: Path,
    source_dir: Path,
    output_dir: Path,
    target_language: str,
    overwrite: bool,
) -> None:
    relative_path = source_file.relative_to(source_dir)
    output_file = output_dir / relative_path

    if output_file.exists() and not overwrite:
        print(f"Skip existing: {output_file}")
        return

    source_text = read_text(source_file).strip()
    if not source_text:
        print(f"Skip empty file: {source_file}")
        return

    output_file.parent.mkdir(parents=True, exist_ok=True)
    translated_text = translate_text(api_key, model, source_text, target_language)
    output_file.write_text(translated_text + "\n", encoding="utf-8")
    print(f"Saved {target_language}: {output_file}")


def main() -> int:
    args = parse_args()
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("Missing OPENAI_API_KEY environment variable.", file=sys.stderr)
        print('Set it first, for example: setx OPENAI_API_KEY "your_api_key_here"', file=sys.stderr)
        return 1

    source_dir = Path(args.source)
    vi_dir = Path(args.vi_dir)
    en_dir = Path(args.en_dir)
    extensions = {extension.lower() if extension.startswith(".") else f".{extension.lower()}" for extension in args.extensions}

    files = collect_files(source_dir, extensions)
    if not files:
        return 0

    vi_dir.mkdir(parents=True, exist_ok=True)
    en_dir.mkdir(parents=True, exist_ok=True)

    for source_file in files:
        print(f"Translating: {source_file}")
        translate_file(api_key, args.model, source_file, source_dir, vi_dir, "Vietnamese", args.overwrite)
        translate_file(api_key, args.model, source_file, source_dir, en_dir, "English", args.overwrite)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""PC1 번역기 어댑터 (Hy-MT2-1.8B-Q8_0.gguf 등 OpenAI 호환 서버용)."""
from __future__ import annotations

import logging

from llm import LLMClient, LLMError

log = logging.getLogger("translator")

SUPPORTED_LANGUAGES: dict[str, str] = {
    "ko": "Korean",
    "en": "English",
    "ja": "Japanese",
    "zh": "Chinese",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "vi": "Vietnamese",
}

LANGUAGE_LABELS: dict[str, str] = {
    "ko": "한국어",
    "en": "English",
    "ja": "日本語",
    "zh": "中文",
    "es": "Español",
    "fr": "Français",
    "de": "Deutsch",
    "vi": "Tiếng Việt",
}


def normalize_lang(lang: str | None, default: str = "ko") -> str:
    code = (lang or "").strip().lower()
    return code if code in SUPPORTED_LANGUAGES else default


class Translator:
    """PC1 OpenAI 호환 번역 서버를 호출해 채팅 메시지를 타겟 언어로 번역한다."""

    def __init__(self, client: LLMClient, target_lang: str = "ko") -> None:
        self.client = client
        self.target_lang = normalize_lang(target_lang)

    def set_target_lang(self, target_lang: str) -> str:
        self.target_lang = normalize_lang(target_lang, default=self.target_lang)
        return self.target_lang

    async def translate(self, text: str, target_lang: str | None = None) -> str:
        """텍스트를 target_lang 으로 번역한다. 실패 시 원문을 그대로 반환한다."""
        if not text or not text.strip():
            return text

        code = normalize_lang(target_lang, default=self.target_lang)
        lang_name = SUPPORTED_LANGUAGES[code]
        system = (
            f"Translate the following chat message into {lang_name}. "
            "Output only the translated text with no explanations, quotes, or extra formatting."
        )
        try:
            translated = await self.client.complete_text(system, text, temperature=0.0)
        except LLMError as e:
            log.warning("번역 실패(원문 유지): %s", e)
            return text

        return translated if translated else text

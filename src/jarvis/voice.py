"""Speech in/out with graceful degradation.

TTS order: pyttsx3 -> a system command (spd-say / espeak / say) -> silent.
STT: SpeechRecognition + microphone if installed, otherwise unavailable.
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
import sys

log = logging.getLogger(__name__)

WAKE_WORDS = ("jarvis", "hey jarvis", "ok jarvis")


class Speaker:
    def __init__(self, rate: int = 175) -> None:
        self.rate = rate
        self.backend = "silent"
        self._engine = None
        self._cmd: list[str] | None = None
        try:
            import pyttsx3

            self._engine = pyttsx3.init()
            self._engine.setProperty("rate", rate)
            self.backend = "pyttsx3"
            return
        except Exception as exc:
            log.debug("pyttsx3 unavailable: %s", exc)
        for cmd in (["spd-say", "-w"], ["espeak"], ["say"]):
            if shutil.which(cmd[0]):
                self._cmd, self.backend = cmd, cmd[0]
                break

    def say(self, text: str) -> None:
        text = re.sub(r"[*_`#]", "", text)
        if self._engine is not None:
            self._engine.say(text)
            self._engine.runAndWait()
        elif self._cmd is not None:
            subprocess.run([*self._cmd, text], check=False, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)  # fmt: skip


class Listener:
    """Microphone input. ``available`` is False when no backend can be loaded."""

    def __init__(self, language: str = "en-US") -> None:
        self.language = language
        self.available = False
        self.error = ""
        try:
            import speech_recognition as sr

            self._sr = sr
            self._recognizer = sr.Recognizer()
            self._recognizer.pause_threshold = 0.8
            self._mic = sr.Microphone()
            self.available = True
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"

    def listen(self, timeout: float = 8.0) -> str | None:
        if not self.available:
            return None
        sr = self._sr
        with self._mic as source:
            self._recognizer.adjust_for_ambient_noise(source, duration=0.3)
            try:
                audio = self._recognizer.listen(source, timeout=timeout, phrase_time_limit=15)
            except sr.WaitTimeoutError:
                return None
        try:
            return self._recognizer.recognize_google(audio, language=self.language)
        except sr.UnknownValueError:
            return None
        except sr.RequestError as exc:
            print(f"[speech service error: {exc}]", file=sys.stderr)
            return None


def strip_wake_word(text: str) -> tuple[bool, str]:
    """Return (was_addressed, rest).

    'Jarvis, what time is it' -> (True, 'what time is it').
    """
    low = text.strip().lower()
    for w in sorted(WAKE_WORDS, key=len, reverse=True):
        if low.startswith(w):
            return True, text.strip()[len(w) :].lstrip(" ,.!?")
    return False, text.strip()

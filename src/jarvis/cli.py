"""Command-line entry point.

jarvis                 interactive chat (text)
jarvis --voice         talk to Jarvis through the microphone
jarvis ask "..."       one-shot question
jarvis serve           local web UI
jarvis eval-nlu        cross-validate the offline intent classifier
jarvis memories        list long-term memories
"""

from __future__ import annotations

import argparse
import logging
import sys

from jarvis import __version__
from jarvis.assistant import Assistant
from jarvis.brains.base import ToolTrace
from jarvis.config import Config

DIM, CYAN, RESET = "\033[2m", "\033[36m", "\033[0m"
if not sys.stdout.isatty():
    DIM = CYAN = RESET = ""


def _confirm(prompt: str) -> bool:
    try:
        return input(f"{CYAN}? {prompt} [y/N] {RESET}").strip().lower() in {"y", "yes"}
    except EOFError:
        return False


def _show_tool(trace: ToolTrace) -> None:
    mark = "✓" if trace.ok else "✗"
    args = ", ".join(f"{k}={v!r}" for k, v in trace.args.items())
    print(f"{DIM}  {mark} {trace.name}({args}){RESET}")


def _notify(text: str) -> None:
    print(f"\n{CYAN}🔔 {text}{RESET}")


def cmd_chat(cfg: Config, mode: str, voice: bool) -> int:
    from jarvis.voice import Listener, Speaker, strip_wake_word

    speaker = Speaker(cfg.speech_rate) if voice or cfg.voice_enabled else None
    listener = Listener() if voice else None
    if listener and not listener.available:
        print(f"Microphone unavailable ({listener.error}); falling back to typed input.")
        print("Install voice extras with: pip install 'jarvis-assistant[voice]'")
        listener = None

    def notify(text: str) -> None:
        _notify(text)
        if speaker:
            speaker.say(text)

    with Assistant(cfg, mode=mode, confirm=_confirm, notify=notify, observer=_show_tool) as jarvis:
        print(f"{CYAN}J.A.R.V.I.S. v{__version__}{RESET}  brain: {jarvis.brain.name}")
        if jarvis.status_note:
            print(f"{DIM}{jarvis.status_note}{RESET}")
        print(f"{DIM}Type /help for commands, /quit to exit.{RESET}")
        while True:
            try:
                if listener:
                    print(f"{DIM}listening… (say 'Jarvis, …'){RESET}")
                    heard = listener.listen()
                    if not heard:
                        continue
                    addressed, text = strip_wake_word(heard)
                    print(f"you (voice): {heard}")
                    if not addressed or not text:
                        continue
                else:
                    text = input("you › ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not text:
                continue
            if text.startswith("/"):
                if _slash(text, jarvis):
                    break
                continue
            try:
                reply = jarvis.ask(text)
            except Exception as exc:
                print(f"jarvis › error: {exc}")
                continue
            print(f"jarvis › {reply.text}")
            if speaker:
                speaker.say(reply.text)
            if reply.should_exit:
                break
    return 0


def _slash(cmd: str, jarvis: Assistant) -> bool:
    """Handle REPL commands. Returns True to exit."""
    name = cmd.split()[0].lower()
    if name in {"/quit", "/exit"}:
        return True
    if name == "/reset":
        jarvis.brain.reset()
        print("Conversation cleared (long-term memory kept).")
    elif name == "/stats":
        stats = jarvis.memory.stats()
        online = getattr(jarvis.brain, "online", jarvis.brain)
        if hasattr(online, "usage"):
            stats.update({f"tokens_{k}": v for k, v in online.usage.items()})
        print("  " + "  ".join(f"{k}={v}" for k, v in stats.items()))
    elif name == "/tools":
        for spec in jarvis.registry:
            print(f"  {spec.name:<18} [{spec.risk.value}] {spec.description}")
    else:
        print("  /tools  list skills    /stats  usage    /reset  clear chat    /quit  exit")
    return False


def cmd_eval_nlu(folds: int) -> int:
    from jarvis.nlu.classifier import DATA_PATH, NaiveBayesClassifier, cross_validate

    texts, labels = NaiveBayesClassifier.load_dataset(DATA_PATH)
    print(f"{len(texts)} examples, {len(set(labels))} intents, {folds}-fold stratified CV\n")
    print(cross_validate(texts, labels, k=folds).render())
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="jarvis", description="Your personal AI assistant.")
    parser.add_argument("--version", action="version", version=f"jarvis {__version__}")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_const", dest="mode", const="offline",
                      help="never call the Claude API")  # fmt: skip
    mode.add_argument("--claude", action="store_const", dest="mode", const="claude",
                      help="require the Claude API (no offline fallback)")  # fmt: skip
    parser.add_argument("--voice", action="store_true", help="use microphone and speech output")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command")
    ask = sub.add_parser("ask", help="ask one question and exit")
    ask.add_argument("question", nargs="+")
    sub.add_parser("serve", help="start the local web UI")
    ev = sub.add_parser("eval-nlu", help="evaluate the offline intent classifier")
    ev.add_argument("--folds", type=int, default=5)
    sub.add_parser("memories", help="list long-term memories")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    run_mode = args.mode or "auto"
    if args.command == "eval-nlu":
        return cmd_eval_nlu(args.folds)
    cfg = Config.load()
    if args.command == "serve":
        from jarvis.web.server import serve

        serve(cfg, run_mode)
        return 0
    if args.command == "memories":
        with Assistant(cfg, mode="offline") as jarvis:
            for m in jarvis.memory.all_memories():
                print(f"#{m.id} [{m.created_at}] {m.text}")
        return 0
    if args.command == "ask":
        try:
            with Assistant(cfg, mode=run_mode, confirm=_confirm, observer=_show_tool) as jarvis:
                print(jarvis.ask(" ".join(args.question)).text)
        except Exception as exc:
            print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        return 0
    return cmd_chat(cfg, run_mode, args.voice)


if __name__ == "__main__":
    raise SystemExit(main())

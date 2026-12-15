"""Command line entry points.

    python -m voiceagent demo        # the scripted call, end to end, one command
    python -m voiceagent simulate    # type at the agent yourself
    python -m voiceagent nlu --text "عايز أحجز بكرة"
    python -m voiceagent audio --wav call.wav
    python -m voiceagent info        # what runs here, what needs a key or a device
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime
from pathlib import Path
from typing import List, Optional, Sequence

from .asr import FasterWhisperASR
from .asr.base import ASREngineUnavailable
from .booking.store import AppointmentStore
from .config import default_config
from .asr.faster_whisper_engine import FasterWhisperASR, CLINIC_PROMPT_AR
from .demo import run_audio_demo, run_demo
from .dialogue.manager import DialogueManager
from .logging_config import configure_logging
from .nlu.base import NLUContext
from .nlu.rules import RuleBasedNLU
from .outputs.writers import SessionWriter
from .tts import available_engines, build_tts
from .tts.base import TTSEngineUnavailable


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voiceagent",
        description="Arabic voice agent for clinic appointment booking.",
    )
    parser.add_argument(
        "--log-level", default="INFO", help="logging level (default: INFO)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="run the scripted demo calls")
    demo.add_argument("--out", type=Path, default=None, help="output directory")
    demo.add_argument("--db", type=Path, default=None, help="SQLite database path")
    demo.add_argument(
        "--today", type=date.fromisoformat, default=None, help="pretend today is this date"
    )
    demo.add_argument(
        "--with-cancel",
        action="store_true",
        help="also run the cancellation call after the booking",
    )
    demo.add_argument(
        "--audio",
        type=Path,
        default=None,
        help="drive one call from a wav file or a directory of per-turn wavs",
    )
    demo.add_argument(
        "--model",
        default=None,
        help="whisper model size for --audio (tiny, base, small, medium, large-v3)",
    )
    demo.add_argument(
        "--no-prompt",
        action="store_true",
        help="do not give speech recognition the clinic vocabulary prompt",
    )

    simulate = sub.add_parser("simulate", help="talk to the agent in a terminal")
    simulate.add_argument("--db", type=Path, default=Path("runs/simulate.db"))
    simulate.add_argument("--out", type=Path, default=Path("runs/simulate"))
    simulate.add_argument("--today", type=date.fromisoformat, default=None)
    simulate.add_argument(
        "--tts",
        choices=("null", "local", "online"),
        default="null",
        help="speech engine for the agent's replies (default: text only)",
    )

    nlu = sub.add_parser("nlu", help="show the understanding of one or more utterances")
    nlu.add_argument("--text", action="append", required=True, help="utterance to parse")
    nlu.add_argument("--today", type=date.fromisoformat, default=None)

    audio = sub.add_parser("audio", help="transcribe a wav file and drive the dialogue")
    audio.add_argument("--wav", type=Path, required=True)
    audio.add_argument("--model", default=None, help="whisper model size")
    audio.add_argument("--db", type=Path, default=Path("runs/audio.db"))
    audio.add_argument("--out", type=Path, default=Path("runs/audio"))
    audio.add_argument("--today", type=date.fromisoformat, default=None)

    sub.add_parser("info", help="show the clinic configuration and engine availability")
    return parser


def _cmd_demo(args: argparse.Namespace) -> int:
    if args.audio is not None:
        engine = FasterWhisperASR(
            model_size=args.model or FasterWhisperASR().model_size,
            language="ar",
            beam_size=5,
            initial_prompt=None if args.no_prompt else CLINIC_PROMPT_AR,
        )
        try:
            run_audio_demo(
                args.audio,
                out_dir=args.out,
                db_path=args.db,
                today=args.today,
                engine=engine,
            )
        except (ASREngineUnavailable, FileNotFoundError) as error:
            print(f"audio demo: {error}", file=sys.stderr)
            return 2
        return 0
    run = run_demo(
        out_dir=args.out, db_path=args.db, today=args.today, include_cancel=args.with_cancel
    )
    return 0 if run.booking is not None else 1


def _cmd_simulate(args: argparse.Namespace) -> int:
    config = default_config()
    store = AppointmentStore(args.db, config)
    manager = DialogueManager(config, store, RuleBasedNLU(), today=args.today)
    writer = SessionWriter(args.out, config)
    try:
        engine = build_tts(args.tts)
    except TTSEngineUnavailable as error:
        print(f"tts: {error}", file=sys.stderr)
        return 2

    print("اكتب ردك واضغط Enter. اكتب خروج للإنهاء.")
    reply = manager.start()
    print(f"AGENT: {reply.text_ar}")
    engine.synthesize(reply.text_ar, args.out / "agent-turn.wav")

    try:
        while True:
            try:
                utterance = input("YOU  : ").strip()
            except EOFError:
                break
            if utterance in {"خروج", "exit", "quit"}:
                break
            if not utterance:
                continue
            reply = manager.handle(utterance)
            print(f"AGENT: {reply.text_ar}")
            engine.synthesize(reply.text_ar, args.out / "agent-turn.wav")
            if reply.escalated:
                break
    except KeyboardInterrupt:
        print("")
    finally:
        manager.close()
        files = writer.write(manager.session, label="simulate")
        store.close()

    print("")
    print(f"outcome : {manager.session.outcome} ({manager.session.final_state})")
    print(f"files   : {files['transcript']}, {files['state']}, {files['summary']}")
    return 0


def _cmd_nlu(args: argparse.Namespace) -> int:
    config = default_config()
    nlu = RuleBasedNLU()
    context = NLUContext(today=args.today or date.today(), config=config)
    for text in args.text:
        result = nlu.parse(text, context)
        print(json.dumps({"text": text, **result.as_dict()}, ensure_ascii=False, indent=2))
    return 0


def _cmd_audio(args: argparse.Namespace) -> int:
    engine = FasterWhisperASR(**({"model_size": args.model} if args.model else {}))
    if not engine.is_available():
        print(
            "speech recognition needs the optional dependency: pip install faster-whisper",
            file=sys.stderr,
        )
        return 2
    try:
        transcription = engine.transcribe(args.wav)
    except (ASREngineUnavailable, FileNotFoundError) as error:
        print(f"asr: {error}", file=sys.stderr)
        return 2

    print(f"model   : {transcription.model_size} ({transcription.engine})")
    print(f"language: {transcription.language}")
    print(f"text    : {transcription.text}")
    for segment in transcription.segments:
        print(f"  {segment.start:6.2f}-{segment.end:6.2f}  {segment.text}")

    if not transcription.text.strip():
        print("nothing recognised; nothing to send to the dialogue", file=sys.stderr)
        return 1

    config = default_config()
    store = AppointmentStore(args.db, config)
    manager = DialogueManager(config, store, RuleBasedNLU(), today=args.today)
    writer = SessionWriter(args.out, config)
    try:
        manager.start()
        reply = manager.handle(transcription.text)
        print(f"AGENT: {reply.text_ar}")
    finally:
        manager.close()
        writer.write(manager.session, label="audio")
        store.close()
    return 0


def _cmd_info(_args: argparse.Namespace) -> int:
    config = default_config()
    print(f"clinic        : {config.clinic_name_en} / {config.clinic_name_ar}")
    print(f"hours         : {config.working_hours_en()}")
    print(f"slot length   : {config.slot_minutes} minutes")
    print(f"horizon       : {config.booking_horizon_days} days")
    print(f"services      : {', '.join(service.name_en for service in config.services)}")
    print(f"rules         : {len(RuleBasedNLU().describe_rules())} intent rules")
    print(f"tts engines   : {available_engines()}")
    print(f"asr available : {FasterWhisperASR().is_available()}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the command line interface."""
    parser = _parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)

    handlers = {
        "demo": _cmd_demo,
        "simulate": _cmd_simulate,
        "nlu": _cmd_nlu,
        "audio": _cmd_audio,
        "info": _cmd_info,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())

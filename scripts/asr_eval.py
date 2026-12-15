"""Measure speech recognition on the committed sample audio.

For each model size this transcribes every turn in a sample audio directory,
computes a word error rate against the text that was spoken, and then feeds the
transcripts through the real dialogue manager in order to see whether a booking
actually comes out the other end.

    python scripts/asr_eval.py --audio docs/sample_audio/booking_call \\
        --model tiny --model base --model small

The report is written to ``<audio>/asr_report.json`` unless ``--out`` is given.
Requires the optional dependency: ``pip install faster-whisper``.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from voiceagent.asr import FasterWhisperASR  # noqa: E402
from voiceagent.asr.base import ASREngineUnavailable  # noqa: E402
from voiceagent.asr.faster_whisper_engine import CLINIC_PROMPT_AR  # noqa: E402
from voiceagent.booking.store import AppointmentStore  # noqa: E402
from voiceagent.config import default_config  # noqa: E402
from voiceagent.dialogue.manager import DialogueManager  # noqa: E402
from voiceagent.nlu.normalize import normalize_arabic  # noqa: E402
from voiceagent.nlu.rules import RuleBasedNLU  # noqa: E402

EVAL_TODAY = date(2026, 12, 15)


def word_error_rate(reference: str, hypothesis: str) -> Dict[str, object]:
    """Word error rate after the same normalisation the agent uses."""
    expected = normalize_arabic(reference).split()
    heard = normalize_arabic(hypothesis).split()
    rows = len(expected) + 1
    cols = len(heard) + 1
    distance = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        distance[i][0] = i
    for j in range(cols):
        distance[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            distance[i][j] = min(
                distance[i - 1][j] + 1,
                distance[i][j - 1] + 1,
                distance[i - 1][j - 1] + (expected[i - 1] != heard[j - 1]),
            )
    errors = distance[rows - 1][cols - 1]
    return {
        "reference_words": len(expected),
        "errors": errors,
        "wer": round(errors / len(expected), 3) if expected else None,
    }


def evaluate(
    audio_dir: Path,
    model_sizes: Sequence[str],
    use_prompt: bool = True,
    run_dialogue: bool = True,
) -> Dict[str, object]:
    """Transcribe, score and optionally book, for each model size."""
    spoken = json.loads((audio_dir / "spoken.json").read_text(encoding="utf-8"))
    turns: List[Dict[str, str]] = spoken["turns"]
    config = default_config()
    results: Dict[str, object] = {"audio_dir": str(audio_dir), "voice": spoken, "models": {}}

    for size in model_sizes:
        engine = FasterWhisperASR(
            model_size=size,
            language="ar",
            beam_size=5,
            initial_prompt=CLINIC_PROMPT_AR if use_prompt else None,
        )
        if not engine.is_available():
            results["models"][size] = {"error": "faster-whisper is not installed"}
            continue

        per_turn = []
        total_errors = 0
        total_words = 0
        for turn in turns:
            transcription = engine.transcribe(audio_dir / turn["file"])
            score = word_error_rate(turn["text"], transcription.text)
            total_errors += int(score["errors"])
            total_words += int(score["reference_words"])
            per_turn.append(
                {
                    "file": turn["file"],
                    "spoken": turn["text"],
                    "heard": transcription.text,
                    **score,
                }
            )

        entry: Dict[str, object] = {
            "prompt": CLINIC_PROMPT_AR if use_prompt else None,
            "beam_size": 5,
            "turns": per_turn,
            "errors": total_errors,
            "reference_words": total_words,
            "wer": round(total_errors / total_words, 3) if total_words else None,
        }

        if run_dialogue:
            store = AppointmentStore(
                Path(tempfile.mkdtemp()) / "asr-eval.db",
                config,
                now=lambda: datetime(2026, 12, 15, 8, 0, 0),
            )
            manager = DialogueManager(
                config,
                store,
                RuleBasedNLU(),
                today=EVAL_TODAY,
                clock=lambda: datetime(2026, 12, 15, 8, 0, 0),
            )
            manager.start()
            fed: List[str] = []
            for item in per_turn:
                if manager.session.final_state in ("ENDED", "ESCALATED"):
                    break
                fed.append(item["heard"])
                manager.handle(item["heard"])
            manager.close()
            booking = manager.session.booking
            entry["dialogue"] = {
                "outcome": manager.session.outcome,
                "final_state": manager.session.final_state,
                "escalation_reason": manager.session.escalation_reason,
                "clarifications": manager.session.clarification_count,
                "booking": None if booking is None else booking.as_dict(),
                "turns_fed": len(fed),
            }
            store.close()

        results["models"][size] = entry
        del engine

    return results


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the evaluation and write the report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True, help="sample audio directory")
    parser.add_argument(
        "--model", action="append", default=None, help="model size, repeatable"
    )
    parser.add_argument("--no-prompt", action="store_true", help="disable the clinic prompt")
    parser.add_argument("--no-dialogue", action="store_true", help="skip the dialogue run")
    parser.add_argument("--out", type=Path, default=None, help="report path")
    args = parser.parse_args(argv)

    sizes = args.model or ["tiny", "base", "small"]
    try:
        report = evaluate(
            args.audio,
            sizes,
            use_prompt=not args.no_prompt,
            run_dialogue=not args.no_dialogue,
        )
    except ASREngineUnavailable as error:
        print(f"asr: {error}", file=sys.stderr)
        return 2

    out = args.out or (args.audio / "asr_report.json")
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    for size, entry in report["models"].items():
        if "error" in entry:
            print(f"{size:>6}: {entry['error']}")
            continue
        dialogue = entry.get("dialogue", {})
        print(
            f"{size:>6}: WER {entry['errors']}/{entry['reference_words']} = "
            f"{100 * (entry['wer'] or 0):.0f}%  dialogue={dialogue.get('outcome')} "
            f"state={dialogue.get('final_state')}"
        )
        for turn in entry["turns"]:
            print(f"         {turn['spoken']!r} -> {turn['heard']!r}")
    print(f"report: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

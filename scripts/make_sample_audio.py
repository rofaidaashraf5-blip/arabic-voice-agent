"""Generate the committed sample audio with a local, offline Arabic voice.

The voice is Piper's ``ar_JO-clartts-medium``, a Jordanian Arabic (MSA) voice
finetuned on the CLArTTS corpus, which is licensed Attribution 4.0 International
(CC BY 4.0). No API key and no network are used at synthesis time, but the voice
model itself has to be downloaded once:

    pip install piper-tts
    curl -L -o ar_JO-clartts-medium.onnx \\
        https://huggingface.co/rhasspy/piper-voices/resolve/main/ar/ar_JO/clartts/medium/ar_JO-clartts-medium.onnx
    curl -L -o ar_JO-clartts-medium.onnx.json \\
        https://huggingface.co/rhasspy/piper-voices/resolve/main/ar/ar_JO/clartts/medium/ar_JO-clartts-medium.onnx.json

    python scripts/make_sample_audio.py --voice ar_JO-clartts-medium.onnx

It writes two sets under ``docs/sample_audio/``:

* ``booking_call/`` - an MSA booking call the voice pronounces naturally
* ``egyptian_colloquial/`` - the demo's Egyptian colloquial turns, kept as
  evidence of how the same pipeline behaves when the voice and the dialect
  disagree
"""

from __future__ import annotations

import argparse
import io
import json
import wave
from pathlib import Path
from typing import List, Sequence

BOOKING_CALL: Sequence[str] = (
    "السلام عليكم",
    "أريد حجز موعد",
    "اسمي أحمد محمود",
    "أريد كشف",
    "بكرة",
    "الساعة العاشرة صباحا",
    "رقمي هو صفر واحد صفر واحد اثنان ثلاثة أربعة خمسة ستة سبعة ثمانية",
    "تمام",
)

EGYPTIAN_COLLOQUIAL: Sequence[str] = (
    "السلام عليكم",
    "ايوه عايز أحجز ميعاد",
    "اسمي أحمد محمود",
    "عايز كشف",
    "بكرة",
    "الساعة 10 الصبح",
    "رقمي 01012345678",
    "تمام",
)

VOICE_CARD = {
    "voice": "piper ar_JO-clartts-medium",
    "language": "ar_JO (Arabic, Jordan), Modern Standard Arabic reading",
    "dataset": "CLArTTS, https://www.clartts.com/",
    "license": "Attribution 4.0 International (CC BY 4.0)",
    "synthesis": "local, offline, no API key",
    "length_scale": 1.3,
}


def _synthesise(
    voice,
    texts: Sequence[str],
    out_dir: Path,
    silence_seconds: float = 0.4,
    length_scale: float = 1.3,
) -> None:
    """Write one wav per utterance plus a single concatenated call wav."""
    from piper_tts import SynthesisConfig

    out_dir.mkdir(parents=True, exist_ok=True)
    config = SynthesisConfig(length_scale=length_scale)
    frames: List[bytes] = []
    params = None
    turns = []
    for index, text in enumerate(texts, start=1):
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav_file:
            voice.synthesize_wav(text, wav_file, syn_config=config)
        buffer.seek(0)
        with wave.open(buffer, "rb") as wav_file:
            params = wav_file.getparams()
            frames.append(wav_file.readframes(wav_file.getnframes()))
        name = f"turn-{index:02d}.wav"
        with wave.open(str(out_dir / name), "wb") as wav_file:
            wav_file.setparams(params)
            wav_file.writeframes(frames[-1])
        turns.append({"file": name, "text": text})

    assert params is not None
    with wave.open(str(out_dir / "booking_call.wav"), "wb") as wav_file:
        wav_file.setparams(params)
        gap = b"\x00" * (params.sampwidth * params.nchannels * int(params.framerate * silence_seconds))
        for index, frame in enumerate(frames):
            wav_file.writeframes(frame)
            if index < len(frames) - 1:
                wav_file.writeframes(gap)

    (out_dir / "spoken.json").write_text(
        json.dumps({**VOICE_CARD, "turns": turns}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> int:
    """Synthesise both committed audio sets."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voice", required=True, help="path to the piper .onnx voice")
    parser.add_argument(
        "--out", type=Path, default=Path("docs/sample_audio"), help="output directory"
    )
    parser.add_argument(
        "--length-scale",
        type=float,
        default=1.3,
        help="speech pace; above 1 is slower, which recognition handles better",
    )
    args = parser.parse_args()

    from piper_tts import PiperVoice  # optional dependency, only needed to regenerate audio

    voice = PiperVoice.load(args.voice, config_path=f"{args.voice}.json")
    _synthesise(voice, BOOKING_CALL, args.out / "booking_call", length_scale=args.length_scale)
    _synthesise(
        voice, EGYPTIAN_COLLOQUIAL, args.out / "egyptian_colloquial", length_scale=args.length_scale
    )
    print(f"wrote {args.out}/booking_call and {args.out}/egyptian_colloquial")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

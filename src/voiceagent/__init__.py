"""Arabic voice agent for clinic appointment booking.

The package is organised around four seams, each with a real implementation and
a narrow interface:

* ``voiceagent.nlu``      - caller understanding (rule based by default, LLM optional)
* ``voiceagent.dialogue`` - the explicit finite state machine that drives the call
* ``voiceagent.booking``  - SQLite appointment store with double-booking protection
* ``voiceagent.asr`` / ``voiceagent.tts`` - speech in and speech out

Everything except the optional speech engines runs on the Python standard
library, offline, with no API key.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]

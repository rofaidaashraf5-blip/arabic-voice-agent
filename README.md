# arabic-voice-agent

A voice agent that holds a real conversation in Egyptian Arabic to book a clinic
appointment: it greets the caller, works out what they want, collects the
details it needs, offers available slots, confirms the booking, cancels or moves
an existing one, answers questions about opening hours and prices, and hands the
call to a human when it is unsure.

The dialogue is an explicit finite state machine with typed slots, validated
values and a full transition log. Nothing about a call is a black box: every
call leaves a transcript, a JSON state record and a readable summary.

It runs offline, with no API key and no audio hardware:

```bash
python -m voiceagent demo
```

That one command runs two scripted calls (one books an appointment, one is
handed to a human), writes their artefacts under `runs/`, and prints a real
booking row read back from SQLite.

## Contents

- [Quick start](#quick-start)
- [How a call works](#how-a-call-works)
- [The state machine](#the-state-machine)
- [Architecture](#architecture)
- [Understanding the caller](#understanding-the-caller)
- [Slots and validation](#slots-and-validation)
- [Booking and double-booking](#booking-and-double-booking)
- [Speech in and speech out](#speech-in-and-speech-out)
- [What a call leaves behind](#what-a-call-leaves-behind)
- [A recorded call](#a-recorded-call)
- [Tests](#tests)
- [What is verified, and what needs a key or hardware](#what-is-verified-and-what-needs-a-key-or-hardware)
- [Known limitations](#known-limitations)
- [ملخص بالعربي](#ملخص-بالعربي)

## Quick start

Requires Python 3.10 or newer. The agent itself needs no third party package.

```bash
git clone <this repo> && cd arabic-voice-agent
python -m pip install -r requirements.txt          # pytest only
export PYTHONPATH=src                              # or: pip install -e .

python -m voiceagent demo                          # scripted call, end to end
python -m voiceagent demo --with-cancel            # plus a cancellation call
python -m voiceagent demo --audio docs/sample_audio/booking_call   # speech in, dialogue out
python -m voiceagent simulate                      # type at the agent yourself
python -m voiceagent nlu --text "عايز أحجز كشف بكرة الساعة 10"
python -m voiceagent info                          # config and engine availability
python -m pytest                                   # the test suite
```

`demo` accepts `--out DIR`, `--db PATH` and `--today YYYY-MM-DD` so a run is
reproducible. Docker is also supported (`docker build -t arabic-voice-agent .`
then `docker run --rm arabic-voice-agent`), with espeak-ng installed in the image
for the offline voice.

## How a call works

1. **Speech in.** A local faster-whisper model turns the caller's audio into
   text. The text simulator skips this step and feeds utterances straight in.
2. **Understanding.** A provider turns the utterance into an intent plus
   entities (name, service, day, time, phone). The default provider is a rule
   engine tuned for Egyptian Arabic and needs no network.
3. **Dialogue.** The finite state machine decides what that means in the current
   state: fill a slot, ask again, offer slots, confirm, cancel, answer a
   question, or escalate.
4. **Validation.** No raw caller string is ever stored. Each slot has one
   validator, so a closed day, a 10:15 appointment or a 10 digit phone number
   becomes a clarifying question instead of a broken booking.
5. **Booking.** A slot is held for a few minutes, then confirmed, against a
   SQLite table that refuses double bookings at the database level.
6. **Speech out.** The reply is spoken through a local or online engine, or
   written as text when no voice is installed.
7. **Artefacts.** Transcript, JSON state record and summary are written for
   every call.

## The state machine

```mermaid
stateDiagram-v2
    [*] --> GREETING
    GREETING --> INTENT_DISCOVERY: call started
    INTENT_DISCOVERY --> INTENT_DISCOVERY: greeting or unclear
    INTENT_DISCOVERY --> COLLECT: caller wants to book
    INTENT_DISCOVERY --> CANCEL_LOOKUP: caller wants to cancel
    INTENT_DISCOVERY --> RESCHEDULE_LOOKUP: caller wants to move a booking
    COLLECT --> COLLECT: slot filled, or value rejected
    COLLECT --> CONFIRM: requested slot is free
    COLLECT --> OFFER_SLOTS: day is full, alternatives offered
    OFFER_SLOTS --> OFFER_SLOTS: caller names another day or time
    OFFER_SLOTS --> CONFIRM: caller accepts an offered slot
    OFFER_SLOTS --> COLLECT: caller rejects the offer
    CONFIRM --> BOOKED: caller confirms
    CONFIRM --> COLLECT: caller says no
    CONFIRM --> OFFER_SLOTS: slot taken between offer and commit
    BOOKED --> CANCEL_LOOKUP: cancel this booking
    BOOKED --> RESCHEDULE_LOOKUP: move this booking
    BOOKED --> ENDED: goodbye
    CANCEL_LOOKUP --> CANCEL_LOOKUP: number not recognised
    CANCEL_LOOKUP --> CANCEL_CONFIRM: booking found
    CANCEL_CONFIRM --> ENDED: cancelled, or kept
    RESCHEDULE_LOOKUP --> COLLECT: booking found, new day wanted
    INFO_ANSWER --> COLLECT: question answered, back to where we were
    ESCALATED --> ENDED
    ENDED --> [*]
```

Every live state can enter `INFO_ANSWER` to answer an hours or price question and
return to the state it interrupted. `ESCALATED` and `ENDED` are terminal.

The table of legal edges lives in `src/voiceagent/dialogue/states.py`. An edge
that is not in the table raises `DialogueError`, so a dialogue bug fails a call
loudly instead of producing a plausible sounding conversation that went
somewhere unexpected. `describe_machine()` returns the same machine as plain
data, and `tests/test_states.py` pins the legal and illegal edges.

Two examples of what that buys:

- `BOOKED -> COLLECT` is illegal, so a confirmed booking can never silently
  restart slot collection.
- `CONFIRM -> OFFER_SLOTS` exists because the slot can be taken between the offer
  and the commit; the agent re-offers instead of writing a conflicting row.

## Architecture

| Module | Responsibility |
| --- | --- |
| `voiceagent/config.py` | Clinic data: services, prices, hours, slot grid, hold length, thresholds |
| `voiceagent/models.py` | Typed records: intents, entities, slots, bookings, transitions, session |
| `voiceagent/nlu/` | Understanding: normalisation, rule engine, optional LLM provider |
| `voiceagent/dialogue/states.py` | The states and the legal edges between them |
| `voiceagent/dialogue/slots.py` | One validator per slot, with spoken error messages |
| `voiceagent/dialogue/manager.py` | The machine: dispatch, slot filling, offers, commit, escalation |
| `voiceagent/booking/store.py` | SQLite appointments, availability, hold, confirm, cancel, reschedule |
| `voiceagent/asr/` | Speech recognition interface and the faster-whisper engine |
| `voiceagent/tts/` | Speech output interface: text only, espeak-ng (offline), gTTS (online) |
| `voiceagent/outputs/` | Transcript, state JSON and summary writers |
| `voiceagent/demo.py` | The scripted calls behind `python -m voiceagent demo` |
| `voiceagent/cli.py` | `demo`, `simulate`, `nlu`, `audio`, `info` |
| `scripts/asr_eval.py` | Measures speech recognition on the sample audio and runs the dialogue on what it heard |
| `scripts/make_sample_audio.py` | Regenerates the committed sample audio with a local Arabic voice |

## Understanding the caller

The default provider, `RuleBasedNLU`, matches named regular expressions over
normalised text. Each rule has a label and a weight, and the winning rule labels
are stored on the turn, so a wrong answer can be traced to the exact rule that
fired:

```json
{
  "text": "عايز أحجز كشف بكرة الساعة 10 الصبح",
  "intent": "book",
  "confidence": 0.9,
  "entities": {"service": "general_checkup", "day": "2026-12-16", "time": "10:00"},
  "matched_rules": ["book.verb", "book.want_slot"]
}
```

Normalisation folds the variants callers actually use (`أحجز` / `احجز` /
`أحجـز`, Arabic-Indic digits, `ة` / `ه`, `ى` / `ي`) while keeping a one to one
character mapping with the original text. That is why a booking made by
`اسمي أحمد محمود` stores `أحمد محمود` with its original letters and not the
folded form.

Confidence is `0.55 + 0.1 * (weight - 1)`, capped at 0.95, minus 0.15 when a
second intent scores within half a point. Anything below
`nlu_confidence_threshold` (0.6) is clarified rather than guessed, and repeated
clarifications escalate. Relative days are resolved against an injected `today`,
so `بكرة`, `يوم الخميس الجاي` and `18/12` are reproducible in tests.

An optional LLM provider sits behind the same `NLUProvider` interface:

```python
from voiceagent.nlu import build_nlu

nlu = build_nlu("llm")   # reads OPENAI_API_KEY; requires_network = True
```

It is never selected implicitly. Without a key `is_available()` is false and
`parse()` raises `MissingAPIKeyError` instead of falling back to the rule engine
and pretending the answer came from the model. See
[what is verified](#what-is-verified-and-what-needs-a-key-or-hardware).

## Slots and validation

| Slot | Accepted | Rejected, and what the caller hears |
| --- | --- | --- |
| `name` | 2 to 40 letters, Arabic or Latin | digits, single letters, intent words ("عايز") |
| `service` | a service id, its Arabic name, or a keyword | unknown service, followed by the list of services |
| `day` | an open day within the 14 day horizon | past dates, Fridays, dates beyond the horizon |
| `time` | a slot start on the 30 minute grid, 09:00 to 17:00 | 10:15, 08:00, 18:00 |
| `phone` | `01[0125]XXXXXXXX` in any spelling, spaces or `+20` | 10 digit numbers, landlines, text |

A rejected value keeps the slot pending, repeats the reason, and counts a
clarification. After `max_clarifications` (2) the call escalates to a human.

## Booking and double-booking

```sql
CREATE UNIQUE INDEX idx_appointments_active_slot
    ON appointments (slot_date, slot_time)
    WHERE status IN ('held', 'confirmed');
```

The guarantee is in the schema, not in Python. A booking is written in two
steps: `hold` inserts a row with a lease (`hold_minutes`, 10 by default), and
`confirm` turns that hold into a confirmed appointment. A second call for the
same slot hits the unique index and gets `SlotUnavailable`, which the dialogue
turns into alternatives. Expired holds are marked `expired` and free the slot
again. Cancelling sets `cancelled` and frees the slot immediately. Writes run in
`BEGIN IMMEDIATE` transactions, so two processes cannot both win the same slot.

`tests/test_booking_store.py` covers each of those paths, including the expiry
path with a clock the test moves forward.

## Speech in and speech out

Speech recognition is `faster-whisper` on the CPU with int8 weights, behind the
`ASREngine` interface. The default model is `tiny`, the smallest that runs here.

Speech output is behind an interface with three engines, each stating whether it
needs a connection:

| Engine | `requires_network` | Available in this environment | Notes |
| --- | --- | --- | --- |
| `null` (default) | no | yes | writes the spoken line to a text file; no audio |
| `local` (espeak-ng) | no | no, the binary is not installed here | installed in the Docker image |
| `online` (gTTS) | **yes** | no, the package is not installed here | needs a network connection on every call |

`build_tts` refuses an engine that cannot run instead of degrading silently, so
a run never claims to have spoken when it wrote text.

### Speech recognition, measured

The audio path was measured, not assumed. `docs/sample_audio/` holds two real
recordings of the same eight turn booking call, made with a local voice and no
API key:

- voice: Piper `ar_JO-clartts-medium`, a Jordanian Arabic (MSA) voice finetuned
  on CLArTTS, licensed **Attribution 4.0 International (CC BY 4.0)**
- `booking_call/`: the call phrased in MSA, which is what this voice reads
- `egyptian_colloquial/`: the demo's Egyptian colloquial turns, same voice
- each directory holds one wav per turn, the whole call as one wav, the spoken
  text (`spoken.json`) and the measurement (`asr_report.json`)
- regenerate with `python scripts/make_sample_audio.py --voice <voice.onnx>`
- re-measure with `python scripts/asr_eval.py --audio docs/sample_audio/booking_call`

Word error rate against the text that was spoken, with the clinic vocabulary
prompt on, CPU, beam 5:

| Model | MSA booking call | Egyptian colloquial set | What the dialogue did |
| --- | --- | --- | --- |
| `tiny` | 68% (19/28 words) | 111% (20/18) | escalated after the clarification limit |
| `base` | 61% (17/28) | 100% (18/18) | escalated |
| `small` | 36% (10/28) | 100% (18/18) | escalated |

None of the three booked from this audio, and that is the honest result. The
detail matters more than the total:

- `small` gets the greeting, the booking intent, the name, the time and the
  spoken phone number (once the digit words are parsed, which the understanding
  layer now does: "صفر واحد صفر واحد ..." becomes `01012345678`). It loses two
  slot words: `كشف` comes back as `كهف` and `بكرة` as `دكرة`.
- Two lost words are enough to exhaust the clarification limit, so the agent
  hands the call to a human instead of booking a service and a day it did not
  hear. That is the safety behaviour working: no booking was written.
- The Egyptian colloquial set is worse than the MSA set at every size because
  the voice is an MSA voice: it reads colloquial text with classical case
  endings, which is out of distribution for the recogniser. The dialect result
  says more about the voice than about real callers.

What would fix it: a larger model. Whisper's Arabic accuracy improves steeply
from `small` to `medium` and `large-v3`, and those are the sizes to use for a
real deployment. They do not fit here: this machine has 1 GB of memory and
`small` already peaks around 400 MB of model weights, so `medium` and above were
not measured. A production system also needs real Egyptian telephone audio for
tuning and evaluation, which no synthetic voice can stand in for.

The audio path itself is wired and runs end to end:

```bash
python -m voiceagent demo --audio docs/sample_audio/booking_call --model small
```

It transcribes, feeds the recognised text into the same dialogue, and writes the
same three artefacts plus `audio-demo.json`. On the committed audio it ends in a
human handoff with the reason recorded, which is what the transcript shows.

## What a call leaves behind

Every call writes three files, named after the call label and session id:

- `<label>-<session>.transcript.txt`: both languages, turn by turn, with the
  intent, confidence and entities of each caller turn, plus the transition log
- `<label>-<session>.state.json`: the full record, slots with their source, the
  booking, every transition, escalation reason and outcome
- `<label>-<session>.summary.md`: a short account for a human: outcome, booking,
  collected slots, dialogue path

## A recorded call

From `docs/sample_call/booked.transcript.txt`, produced by
`python -m voiceagent demo --today 2026-12-15`:

```text
[02] CALLER (INTENT_DISCOVERY) intent=book confidence=0.95
     AR: ايوه عايز أحجز ميعاد

[02] AGENT  (COLLECT)
     AR: اسمك إيه من فضلك؟
     EN: What name should I put on the booking?

[03] CALLER (COLLECT) intent=provide_info confidence=0.75 entities: name=أحمد محمود
     AR: اسمي أحمد محمود

[04] CALLER (COLLECT) intent=book confidence=0.65 entities: service=general_checkup
     AR: عايز كشف

[05] CALLER (COLLECT) intent=provide_info confidence=0.75 entities: day=2026-12-16
     AR: بكرة

[06] CALLER (COLLECT) intent=provide_info confidence=0.75 entities: time=10:00
     AR: الساعة 10 الصبح

[07] CALLER (COLLECT) intent=provide_info confidence=0.75 entities: phone=01012345678
     AR: رقمي 01012345678

[07] AGENT  (CONFIRM)
     AR: هسجل لك كشف عام يوم الأربعاء 16/12 الساعة 10:00 الصبح باسم أحمد محمود على رقم 0101 234 5678. أأكد؟
     EN: I will book a general check-up on Wednesday 16/12 at 10:00 for أحمد محمود on 01012345678. Confirm?

[08] CALLER (CONFIRM) intent=affirm confidence=0.8
     AR: تمام

[08] AGENT  (BOOKED)
     AR: اتأكد الحجز. كشف عام يوم الأربعاء 16/12 الساعة 10:00 الصبح، ورقم الحجز BD6D0336252E.
     EN: Your booking is confirmed. general check-up on Wednesday 16/12 at 10:00, booking reference BD6D0336252E.

State transitions
  turn 00: GREETING -> INTENT_DISCOVERY (call_started) greeting played
  turn 02: INTENT_DISCOVERY -> COLLECT (caller_wants_booking)
  turn 03: COLLECT -> COLLECT (collected:name) valid value accepted
  turn 04: COLLECT -> COLLECT (collected:service) valid value accepted
  turn 05: COLLECT -> COLLECT (collected:day) valid value accepted
  turn 06: COLLECT -> COLLECT (collected:time) valid value accepted
  turn 07: COLLECT -> COLLECT (collected:phone) valid value accepted
  turn 07: COLLECT -> CONFIRM (requested_slot_available) 2026-12-16 10:00
  turn 08: CONFIRM -> BOOKED (booked) bd6d0336252e
  turn 09: BOOKED -> ENDED (ended:caller_said_goodbye)
```

The booking in that transcript is a row in `appointments`, written through
`hold` then `confirm`. `docs/sample_call/` also holds the escalation call and a
cancellation call that frees the slot again.

## Tests

```bash
python -m pytest
```

Result on the development machine (Python 3.10.12, Linux):

```text
147 passed in 0.22s
```

What they cover:

| File | Covers |
| --- | --- |
| `tests/test_normalize.py` | letter folding, digits, punctuation, span mapping |
| `tests/test_nlu.py` | 16 fixed Arabic utterances, day/time/phone/name extraction, confidence, the LLM provider without a key |
| `tests/test_slots.py` | every validator, including each rejection reason |
| `tests/test_booking_store.py` | availability, holds, double booking, expiry, cancel, reschedule |
| `tests/test_dialogue.py` | full booking, clarification loop, invalid phone, closed day, taken slot, hours and price, cancel, reschedule, illegal transition |
| `tests/test_escalation.py` | human handoff on request, after repeated clarification, after repeated bad slots |
| `tests/test_states.py` | legal and illegal edges, the machine's description |
| `tests/test_outputs.py` | the three artefacts and their contents |
| `tests/test_speech.py` | engine availability, refusal of unavailable engines, ASR errors |
| `tests/test_demo.py` | the demo's real booking, its artefacts, the escalation call, cancellation, manifest |
| `tests/test_audio_demo.py` | the audio path with a stub recogniser: recognised turns book, unusable recognition escalates, single file segments, missing path |

## What is verified, and what needs a key or hardware

Verified by running it here:

- the whole dialogue, slot filling, validation, offers, confirmation, cancel and
  reschedule, with no network and no key
- double-booking prevention, hold expiry and cancellation against SQLite
- the 147 test suite above
- `faster-whisper` on the CPU with `tiny`, `base` and `small`, measured against
  real audio: word error rates of 68%, 61% and 36% on the MSA booking call, and
  111%, 100% and 100% on the Egyptian colloquial set. The Arabic code path runs
  end to end from wav to a dialogue decision, and the decision on this audio is
  to escalate
- spoken digit words becoming a phone number, and spoken hour words becoming a
  time ("الساعة العاشرة صباحا" is 10:00)
- the demo command producing a real, confirmed booking row, from a fresh clone

Not verified, because it needs something this environment does not have:

- **Arabic recognition good enough to book.** No model measured here books from
  the sample audio. `medium` and `large-v3` are the likely fix and need more than
  this machine's 1 GB of memory, so they are untested
- **real Egyptian telephone audio.** The committed audio is synthetic; a real
  caller on a phone line is not represented, and dialect accuracy on real audio
  remains unmeasured
- **LLM provider** (`build_nlu("llm")`): needs `OPENAI_API_KEY` and a network
  connection. The request and response handling is written and unit tested only
  for the no-key path, never against the live API
- **online TTS** (gTTS): needs the package and a network connection
- **local TTS** (espeak-ng): needs the system binary; it is installed in the
  Docker image, which was not built here
- **Docker image**: the Dockerfile is provided but was not built in this
  environment
- **live telephony**: nothing here connects to a phone line; `--audio` takes a
  wav file or a directory of wav files you supply

## Known limitations

- The rule engine is tuned for the phrasings in `tests/test_nlu.py` and the demo
  scripts. Unusual phrasing falls below the confidence threshold and is
  clarified or escalated rather than guessed at, which is the intended trade.
- One chair, one calendar: every service shares the same slot grid, and
  availability is per slot rather than per service. `available_slots` takes a
  `service` argument for the day that changes.
- Times and dates are handled in the machine's local timezone. Set `TZ` (the
  Docker image runs in the container's timezone) if the clinic is elsewhere.
- The dialogue speaks Modern Standard-ish Egyptian Arabic with fixed phrasings;
  there is no per-clinic script editing yet.
- Holds expire in ten minutes; a caller who confirms after that is asked again.
- Speech recognition accuracy depends on the model size and on the audio
  quality; the default `tiny` model is chosen to fit small machines, and it is
  not good enough for Arabic in practice. Use `--model base` or `--model small`.
- Spoken phone numbers are the weakest part of the audio path: recognition
  writes them as words, and the dialogue reads digit words back, but a misheard
  digit is only caught by the readback confirmation before the booking.
- The sample audio is synthesised, so it measures the pipeline and the models,
  not a real caller's dialect.

## ملخص بالعربي

الريبو فيه وكيل صوتي بيحجز مواعيد في عيادة بالمصري: بيرحب بالمستخدم، يفهم هو عايز
يحجز ولا يلغي ولا يغيّر ميعاد ولا بيسأل عن المواعيد والأسعار، بيجمع الاسم والخدمة
واليوم والساعة والموبايل، بيتأكد من كل قيمة قبل ما يخزنها، بيعرض المواعيد الفاضية،
بيأكد الحجز ويسجله في قاعدة بيانات SQLite بتمنع حجز نفس الميعاد مرتين، وبيحوّل
المكالمة لموظف لو مش متأكد أو العميل طلب حد بشري.

الحوار كله آلة حالة واضحة (Finite State Machine) وكل خطوة متسجلة، وكل مكالمة بتطلع
تلات ملفات: نص المكالمة، وملف JSON بحالة الجلسة كاملة، وملخص مقروء. الكلام بيتحول
لنص بـ faster-whisper محلي، والردود بتتقرأ بصوت محلي (espeak-ng) أو أونلاين (gTTS)
أو تتكتب كنص لو مفيش صوت متاح.

الكلام بيتحول لنص محليًا بـ faster-whisper، وفيه قياس حقيقي في `docs/sample_audio/`: الموديلات tiny و base و small جرّبت على تسجيل عربي، ونسبة الخطأ كانت ٦٨٪ و ٦١٪ و ٣٦٪ على مكالمة بالفصحى، و١٠٠٪+ على نسخة بالعامية المصرية. يعني الموديلات الصغيرة دي مش كفاية للحجز من الصوت، والوكيل بيسأل تاني وبيحوّل لموظف بدل ما يحجز على كلام غلط. الحل: موديل أكبر (medium أو large-v3) بيحتاج رامات أكتر من المتاح هنا، وتسجيلات حقيقية بالمصري.

كل حاجة بتشتغل أوفلاين من غير أي API key، ما عدا حاجتين اختياريتين: مزوّد LLM
(محتاج مفتاح وإنترنت) والصوت الأونلاين. التشغيل بأمر واحد:

```bash
python -m voiceagent demo
```

والاختبارات: `python -m pytest` (147 اختبار ناجح).

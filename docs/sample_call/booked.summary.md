# Call summary

- Session: `call-f422eb60`
- Outcome: **booked**
- Final state: `ENDED`
- Turns: 19 (9 caller, 10 agent)
- Clarifying questions asked: 0
- Escalated to a human: no

## Booking

- Reference: `BD6D0336252E`
- When: 2026-12-16 at 10:00
- Service: كشف عام (general check-up)
- Patient: أحمد محمود
- Phone: 01012345678
- Status: **confirmed**

## Collected slots

| Slot | Value | Source |
| --- | --- | --- |
| name | أحمد محمود | caller_utterance |
| service | general_checkup | caller_utterance |
| day | 2026-12-16 | caller_utterance |
| time | 10:00 | caller_utterance |
| phone | 01012345678 | caller_utterance |

## Dialogue path

- turn 00: `GREETING` -> `INTENT_DISCOVERY` (call_started)
- turn 01: `INTENT_DISCOVERY` -> `INTENT_DISCOVERY` (caller_greeted)
- turn 02: `INTENT_DISCOVERY` -> `COLLECT` (caller_wants_booking)
- turn 03: `COLLECT` -> `COLLECT` (collected:name)
- turn 04: `COLLECT` -> `COLLECT` (collected:service)
- turn 05: `COLLECT` -> `COLLECT` (collected:day)
- turn 06: `COLLECT` -> `COLLECT` (collected:time)
- turn 07: `COLLECT` -> `COLLECT` (collected:phone)
- turn 07: `COLLECT` -> `CONFIRM` (requested_slot_available)
- turn 08: `CONFIRM` -> `BOOKED` (booked)
- turn 09: `BOOKED` -> `ENDED` (ended:caller_said_goodbye)

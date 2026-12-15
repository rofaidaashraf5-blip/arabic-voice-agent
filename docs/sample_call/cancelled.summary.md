# Call summary

- Session: `call-23d37842`
- Outcome: **cancelled**
- Final state: `ENDED`
- Turns: 7 (3 caller, 4 agent)
- Clarifying questions asked: 0
- Escalated to a human: no

## Booking

- Reference: `BD6D0336252E`
- When: 2026-12-16 at 10:00
- Service: كشف عام (general check-up)
- Patient: أحمد محمود
- Phone: 01012345678
- Status: **cancelled**

## Dialogue path

- turn 00: `GREETING` -> `INTENT_DISCOVERY` (call_started)
- turn 01: `INTENT_DISCOVERY` -> `CANCEL_LOOKUP` (caller_wants_cancellation)
- turn 02: `CANCEL_LOOKUP` -> `CANCEL_CONFIRM` (booking_found)
- turn 03: `CANCEL_CONFIRM` -> `ENDED` (booking_cancelled)

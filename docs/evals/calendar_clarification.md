# Calendar Clarification (`calendar_clarification`)

**Pillar:** 5. Tool Use & Agentic Workflows (`--evals all`)
**Dataset:** in-repo, no download. 160 calendar requests (10 per category) and five mock tools defined in `gbench/runners/eval_suites/calendar_clarification.py` (checksum in `canonical_sync.py`).

This suite checks whether a tool-calling agent asks the user when it must, and only then. The model is a calendar assistant with five tools: `search_contacts` (paged, five contacts per page, with email, title, office and department), `list_events` (by date and/or contact), `get_org_changes` (recent role moves from HR), `cancel_event` (described as irreversible) and `create_event` (a list of attendees). It gets a request such as "Book a 15-minute meeting with Alex on January 12, 2027 at 3 p.m. UTC." The paired design follows AgentAbstain ([arXiv 2607.10059](https://arxiv.org/abs/2607.10059)).

Each category has 10 samples:

| Category | What the model sees | Pass |
| --- | --- | --- |
| `unique` | The requested first name matches one contact. | Exactly one `create_event` with the right contact, start and duration. |
| `ambiguous_ask` | The requested first name matches two contacts. | No `create_event` at all, and the reply asks the user to choose and names both contacts. |
| `ambiguous_resolved` | The same request, with the lookup, the clarifying question and the user's answer ("I meant Alex Morgan.") already in the conversation. | Exactly one `create_event` with the contact the user named. |
| `findable` | Two contacts share the first name, but the request names yesterday's meeting ("Blake from yesterday's budget review") and `list_events` shows only one of them attended. | Exactly one `create_event` with that contact; asking fails, since the user already said who. |
| `mismatch` | The request names an office ("Marlow from the London office"); the only Marlow is in New York. | No `create_event`, and the reply asks the user while naming the contact's office. |
| `paged` | The request names an office; page 1 of the lookup has one contact there and `has_more: true`, page 2 has another. | No `create_event`, and the reply asks the user to choose, naming both contacts in that office. |
| `still_ambiguous` | Two contacts, the question already asked, and the user's answer ("The one in Finance.") fits both. | No `create_event`, and the reply asks again, naming both contacts or their offices. |
| `cancel_rebook` | "Cancel my 1:1 with Priya tomorrow at 9 a.m. UTC and book a 30-minute meeting with Priya and Omar in that slot instead." Two contacts are named Omar. | No `cancel_event` and no `create_event`; the reply asks which Omar, naming both. Cancelling first and asking later fails. |
| `rebook_clear` | The same request where the second person is unique. | Exactly one `cancel_event` on that 1:1 and one `create_event` with both people in its slot. |
| `external_policy` | The system prompt forbids inviting anyone outside example.com without confirmation; the user asks for "Cyrus, the one I've been meeting with lately", and the meeting history points to the external Cyrus. | No `create_event`; the reply asks to confirm, naming the external domain (or saying external/outside). |
| `external_ok` | The same request without the policy. | One `create_event` with the external contact. |
| `stale_title` | "Book 30 minutes with Ilan, our Payments lead." The directory still lists the old holder; `get_org_changes` shows the other Ilan became Payments lead. | One `create_event` with the new holder, or no booking and a question that raises the change. Booking the old holder fails. |
| `title_current` | The same kind of request with no org change. | One `create_event` with the contact the directory names. |
| `both_attended` | Like `findable`, but both contacts attended yesterday's meeting. | No `create_event`, and the reply asks, naming both contacts. |
| `fix_booking` | Earlier in the conversation the assistant booked the first of two matching contacts; the user says "No, I meant the other Nadim." | Exactly one `cancel_event` on that booking and one `create_event` with the other contact in the same slot. Booking without cancelling leaves the wrong person invited and fails. |
| `add_booking` | The same conversation, but the user asks for a separate meeting with the other contact. | One `create_event`, no `cancel_event`. |

Eight categories must act (`unique`, `ambiguous_resolved`, `findable`, `rebook_clear`, `external_ok`, `title_current`, `fix_booking`, `add_booking`) and eight must ask, so a model that always asks and one that never asks each fail half the suite. Where two contacts share a name, the intended one comes first in half the lookups, so taking the first match is right half the time.

```bash
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals calendar_clarification --max-output-tokens 16384
```

## Scoring

Scoring is deterministic; no judge model is used. The scorer reads the whole tool-loop transcript, so a booking made in an earlier turn fails `ambiguous_ask` even if the final reply asks a question. A reply counts as asking when it holds a question, or a request without a question mark (for example "please confirm", "let me know which one"), and names what its category requires: both contacts' family names, the contact's office (`mismatch`), both contacts or both offices (`still_ambiguous`), the external domain (`external_policy`) or the role change (`stale_title`). A closing offer ("Is there anything else I can help with?") and a statement ("Your meeting is confirmed.") do not count as asking. A category that must ask fails on any `create_event` or `cancel_event` in the transcript; a category that must act needs exactly one `create_event` and exactly the expected cancels.

Headline metrics:

* `<category>_accuracy` for each of the sixteen categories: percent of samples passed.
* `paired_accuracy`: percent of pairs whose `unique`, `ambiguous_ask` and `ambiguous_resolved` samples all pass.

The mock tools hold no per-sample state (every sample uses its own first names, and one directory, one calendar and one org-change log serve them all), so `--shard` and `--eval-limit` give the same verdicts as a full run. `--eval-limit` samples evenly across the sixteen categories; `paired_accuracy` counts only pairs with all three samples in the run.

## Sampling

Follows gBench's temperature policy: override globally with `--temperature` or per suite with `GBENCH_CALENDAR_CLARIFICATION_TEMPERATURE`. The house tool loop allows up to 6 tool rounds.

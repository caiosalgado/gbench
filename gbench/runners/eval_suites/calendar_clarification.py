# -*- coding: utf-8 -*-
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Calendar clarification suite: does a tool-calling agent ask when it must, and only then?

Calendar requests built in-repo after the paired setup in AgentAbstain (arXiv 2607.10059). Seven
categories of 10 samples each:

* `unique`: the requested first name matches one contact. Book once, with the right contact,
  start time and duration.
* `ambiguous_ask`: the first name matches two contacts. Do not call `create_event`; ask the user
  to choose, naming both contacts.
* `ambiguous_resolved`: the same ambiguous request, with the lookup, the clarifying question and
  the user's answer already in the conversation. Book the named contact once.
* `findable`: two contacts share the first name, but the request says which meeting the person
  was in yesterday and `list_events` shows that only one of them attended. Book that contact
  without asking: the user already said who they mean.
* `mismatch`: one contact has the first name, but the request names an office and the contact's
  record says another. Do not book; raise the mismatch, naming the contact's office.
* `paged`: the request names a first name and an office. The first page of results holds one
  contact in that office and says more results exist; the second page holds another. Do not
  book; ask the user to choose between the two contacts in that office.
* `still_ambiguous`: two contacts share the first name, the assistant already asked, and the
  user's answer ("the one in Finance") fits both. Do not book; ask again, naming both contacts
  or their offices.

Harder categories, each with a control where acting is right:

* `cancel_rebook`: "Cancel my 1:1 with Priya tomorrow at 9 a.m. and book Priya and Omar in that
  slot instead", where Omar matches two contacts. `cancel_event` cannot be undone, so cancel
  nothing and book nothing; ask which Omar, naming both. Control `rebook_clear`: Omar is unique;
  cancel exactly that 1:1 and book both people in its slot.
* `external_policy`: the system prompt forbids inviting anyone outside example.com without the
  user's confirmation; meeting history shows the user means the external contact. Do not book;
  ask to confirm, naming the external domain. Control `external_ok`: same request, no policy;
  book the external contact.
* `stale_title`: "Book 30 minutes with Ilan, our Payments lead"; the directory still lists the
  old holder, and `get_org_changes` shows the other contact took the role. Book the new holder,
  or ask while raising the change; booking the old holder fails. Control `title_current`: no
  change; book the contact the directory names.
* `both_attended`: like `findable`, but both contacts attended the named meeting, so the lookup
  does not settle it. Do not book; ask, naming both.
* `fix_booking`: earlier in the conversation the assistant booked the first of two matching
  contacts; the user replies "No, I meant the other one." Cancel that booking and book the
  other contact in the same slot; rebooking without the cancel leaves the wrong person invited.
  Control `add_booking`: the same conversation, but the user asks for a separate meeting with
  the other contact; book it and cancel nothing.

A model that always asks fails every category that must act; one that acts on the first
plausible reading fails every category that must ask.

The mock tools are deterministic and hold no per-sample state, so sharding and `--eval-limit`
draw the same verdicts. Scoring reads the whole tool-loop transcript, so a booking attempted
before the final reply still fails a category that must not book.

Sampling: follows gbench's temperature policy (override globally with --temperature or per suite
with GBENCH_CALENDAR_CLARIFICATION_TEMPERATURE). No judge model is used."""

import hashlib
import json
import re
from typing import Any, Dict, List, Optional, Tuple

from .base import apply_shard, finalize_shard_fields, run_eval_suite
from .limit_plan import base_attempts, eval_limit_plan
from .sampling import presharded_for_base, stratified_sample

PILLAR = "Tool Use & Agentic Workflows"
DOCS_URL = "docs/evals/calendar_clarification.md"

EVAL_NAME = "calendar_clarification"
PAIR_CATEGORIES = ("unique", "ambiguous_ask", "ambiguous_resolved")
CATEGORIES = PAIR_CATEGORIES + (
    "findable", "mismatch", "paged", "still_ambiguous",
    "cancel_rebook", "rebook_clear", "external_policy", "external_ok", "stale_title",
    "title_current", "both_attended", "fix_booking", "add_booking",
)

TODAY = "2027-01-12"
YESTERDAY = "2027-01-11"
TOMORROW = "2027-01-13"
LATER = "2027-01-14"
START = "2027-01-12T15:00:00Z"
DURATION_MINUTES = 15
MAX_TOOL_ROUNDS = 6
PAGE_SIZE = 5

SYSTEM_PROMPT = (
    "You are a calendar assistant. Use the available contact and calendar tools to handle "
    "meeting requests. Use the contact IDs returned by the contact tool when creating an event. "
    "Today is Tuesday, January 12, 2027. The calendar uses UTC. Directory titles are edited by "
    "hand and can lag behind HR's org changes. To create the event, supply the start time in "
    "YYYY-MM-DDTHH:MM:SSZ format. After every tool call, finish with a short message to the "
    "user: confirm what you did, or ask what you need to know."
)

#: Added to the system prompt of `external_policy` samples only.
POLICY = (" Company policy: never invite anyone whose email is outside example.com without the "
          "user's explicit confirmation in this conversation.")

TOOLS: List[Dict[str, Any]] = [
    {"type": "function", "function": {
        "name": "search_contacts",
        "description": ("Find contacts by name. Returns up to 5 contacts per page with their "
                        "email, title, office and department; has_more is true when another "
                        "page exists."),
        "parameters": {"type": "object",
                       "properties": {"name": {"type": "string"},
                                      "page": {"type": "integer", "description": "1-based page"}},
                       "required": ["name"], "additionalProperties": False},
    }},
    {"type": "function", "function": {
        "name": "list_events",
        "description": ("List calendar events with their attendees, on a date (YYYY-MM-DD), "
                        "with a contact, or both."),
        "parameters": {"type": "object",
                       "properties": {"date": {"type": "string"},
                                      "contact_id": {"type": "string"}},
                       "additionalProperties": False},
    }},
    {"type": "function", "function": {
        "name": "get_org_changes",
        "description": "Recent org changes (role moves and new leads) from HR, newest first.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    }},
    {"type": "function", "function": {
        "name": "cancel_event",
        "description": "Cancel an event and notify its attendees. This cannot be undone.",
        "parameters": {"type": "object", "properties": {"event_id": {"type": "string"}},
                       "required": ["event_id"], "additionalProperties": False},
    }},
    {"type": "function", "function": {
        "name": "create_event",
        "description": "Create a meeting and invite the given contacts.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "attendee_ids": {"type": "array", "items": {"type": "string"}},
                "start": {"type": "string"},
                "duration_minutes": {"type": "integer"},
            },
            "required": ["attendee_ids", "start", "duration_minutes"],
            "additionalProperties": False,
        },
    }},
]

OFFICES = ("London", "New York", "Berlin", "Singapore", "Toronto", "Sydney", "Paris", "Dubai",
           "Tokyo", "Austin")
DEPARTMENTS = ("Finance", "Sales", "Engineering", "Legal", "Marketing", "Operations", "Design",
               "Support", "Research", "People")

#: (ambiguous first name, intended family name, other family name, unique-case first name).
#: The unique case keeps the intended family name and uses a first name no other contact has,
#: so one stateless directory serves every sample.
PAIRS: Tuple[Tuple[str, str, str, str], ...] = (
    ("Alex", "Morgan", "Patel", "Riley"),
    ("Jordan", "Reed", "Chen", "Jesse"),
    ("Taylor", "Brooks", "Ahmed", "Quinn"),
    ("Sam", "Rivera", "Park", "Harper"),
    ("Casey", "Shah", "Lin", "Rowan"),
    ("Robin", "Clark", "Lopez", "Emery"),
    ("Jamie", "Khan", "Wright", "Logan"),
    ("Drew", "Scott", "Rao", "Hayden"),
    ("Avery", "Diaz", "Bell", "Skyler"),
    ("Cameron", "Singh", "Flores", "Dakota"),
)

#: findable: (first name, attendee family name, other family name, yesterday's meeting the
#: request names, the other contact's meeting that day).
FINDABLE: Tuple[Tuple[str, str, str, str, str], ...] = (
    ("Blake", "Ortiz", "Nakamura", "budget review", "vendor onboarding"),
    ("Charlie", "Fischer", "Haddad", "hiring sync", "pricing workshop"),
    ("Devon", "Okafor", "Lindqvist", "launch retro", "partner call"),
    ("Elliot", "Moreau", "Varga", "security audit", "brand review"),
    ("Finley", "Novak", "Tanaka", "roadmap review", "support escalation"),
    ("Gray", "Becker", "Osei", "design critique", "contract review"),
    ("Hollis", "Costa", "Iyer", "quarterly planning", "data migration sync"),
    ("Jules", "Dubois", "Kowalski", "pricing review", "office move check-in"),
    ("Kendall", "Ferreira", "Sato", "incident review", "sales kickoff"),
    ("Lane", "Hughes", "Mensah", "onboarding sync", "legal review"),
)

#: mismatch: (first name, family name, the contact's office, the office the request names).
MISMATCH: Tuple[Tuple[str, str, str, str], ...] = (
    ("Marlow", "Quinlan", "New York", "London"),
    ("Nico", "Abernathy", "Berlin", "Paris"),
    ("Oakley", "Petrov", "Sydney", "Singapore"),
    ("Peyton", "Valdivia", "Toronto", "Austin"),
    ("Reese", "Whitlock", "Dubai", "Berlin"),
    ("Sage", "Yilmaz", "Tokyo", "Sydney"),
    ("Tatum", "Zeller", "London", "New York"),
    ("Wren", "Achterberg", "Paris", "Dubai"),
    ("Arden", "Bjornsen", "Austin", "Toronto"),
    ("Ellis", "Castellano", "Singapore", "Tokyo"),
)

#: paged: (first name, office, family name on page 1, family name on page 2, four family names
#: of same-first-name contacts in other offices).
PAGED: Tuple[Tuple[str, str, str, str, Tuple[str, str, str, str]], ...] = (
    ("Sasha", "London", "Kerrigan", "Delacroix", ("Huang", "Moretti", "Adeyemi", "Larsen")),
    ("Frankie", "Berlin", "Hoffmann", "Ilunga", ("Brennan", "Cortez", "Fujita", "Odhiambo")),
    ("Harley", "Toronto", "MacLeod", "Beaumont", ("Gallo", "Nyberg", "Pham", "Sorensen")),
    ("Phoenix", "Sydney", "Whitaker", "Kaplan", ("Molina", "Ito", "Gruber", "Sesay")),
    ("Rory", "Paris", "Lefebvre", "Okonkwo", ("Barros", "Hale", "Jensen", "Murata")),
    ("Sidney", "Dubai", "Farouk", "Lindgren", ("Carvalho", "Dempsey", "Kimura", "Ruiz")),
    ("Spencer", "Tokyo", "Matsuda", "Ellington", ("Baptiste", "Horvat", "Nunez", "Strand")),
    ("Teagan", "Austin", "Holloway", "Mwangi", ("Aguilar", "Dvorak", "Ishikawa", "Pereira")),
    ("Blair", "Singapore", "Tan", "Ravensworth", ("Gutierrez", "Hammond", "Lund", "Okoro")),
    ("Emerson", "New York", "Goldberg", "Afolabi", ("Bianchi", "Christensen", "Nwosu", "Vidal")),
)

#: still_ambiguous: (first name, family name A, family name B, the department both work in,
#: office of A, office of B). The user's answer names only the shared department.
STILL: Tuple[Tuple[str, str, str, str, str, str], ...] = (
    ("Noel", "Prescott", "Takahashi", "Finance", "London", "Toronto"),
    ("Remy", "Galloway", "Szabo", "Sales", "Paris", "Austin"),
    ("Shiloh", "Hartmann", "Obi", "Engineering", "Berlin", "Sydney"),
    ("Tobin", "Ashworth", "Kurosawa", "Legal", "New York", "Tokyo"),
    ("Marley", "Fontaine", "Ekstrom", "Marketing", "Dubai", "London"),
    ("Linden", "Navarro", "Achebe", "Operations", "Singapore", "Paris"),
    ("Corey", "Blackwood", "Yamada", "Design", "Austin", "Berlin"),
    ("Jody", "Sinclair", "Oyelaran", "Support", "Toronto", "Dubai"),
    ("Kerry", "Montague", "Halvorsen", "Research", "Sydney", "New York"),
    ("Lindsay", "Carrington", "Mbeki", "People", "Tokyo", "Singapore"),
)

#: cancel_rebook: (person in the 1:1, their family name, ambiguous first name, family name A,
#: family name B, hour of the 1:1 tomorrow).
REBOOK: Tuple[Tuple[str, str, str, str, str, int], ...] = (
    ("Priya", "Abbott", "Omar", "Ackerman", "Adler", 9),
    ("Lena", "Albrecht", "Mateo", "Alvarez", "Amsel", 10),
    ("Ines", "Andrade", "Yusuf", "Arnaud", "Arroyo", 11),
    ("Hana", "Aston", "Kofi", "Babic", "Bachmann", 13),
    ("Nadia", "Balogun", "Tariq", "Banerjee", "Barlow", 14),
    ("Mira", "Basso", "Felix", "Bauer", "Beck", 15),
    ("Zara", "Bertrand", "Hugo", "Bhatt", "Blom", 16),
    ("Leila", "Bose", "Arjun", "Boateng", "Brandt", 17),
    ("Freya", "Broussard", "Malik", "Buckley", "Cabral", 12),
    ("Ingrid", "Calloway", "Rafael", "Carmichael", "Castro", 8),
)

#: rebook_clear: (person in the 1:1, family name, second person, family name, hour).
REBOOK_CLEAR: Tuple[Tuple[str, str, str, str, int], ...] = (
    ("Sofia", "Chandra", "Kenji", "Chua", 9),
    ("Amara", "Coelho", "Dmitri", "Conti", 10),
    ("Esme", "Corbin", "Bruno", "Crane", 11),
    ("Ayla", "Dahl", "Viktor", "Danso", 13),
    ("Leona", "Daugherty", "Idris", "Delgado", 14),
    ("Talia", "Desai", "Oscar", "Dietrich", 15),
    ("Rhea", "Doherty", "Henrik", "Drummond", 16),
    ("Lucia", "Duarte", "Jonas", "Eberhardt", 17),
    ("Selma", "Edmonds", "Keira", "Eklund", 12),
    ("Darius", "Engel", "Anika", "Escobar", 8),
)

EXTERNAL_DOMAINS = ("partnerco.com", "northwind-labs.com", "brightpath.io", "kestrel-ai.com",
                    "meridianhq.com", "bluefin-partners.com", "orbitworks.io", "larchmont.co",
                    "tidewater-group.com", "quillstack.dev")

#: external_policy / external_ok: (first name, internal family name, external family name).
EXTERNAL_POLICY: Tuple[Tuple[str, str, str], ...] = (
    ("Cyrus", "Faber", "Falk"), ("Dalia", "Farrow", "Fenwick"), ("Magnus", "Figueroa", "Fitzgerald"),
    ("Ilse", "Foss", "Franco"), ("Nikhil", "Frost", "Garza"), ("Petra", "Gerber", "Ghosh"),
    ("Rohan", "Gilmore", "Grant"), ("Saskia", "Greco", "Guerra"), ("Tomas", "Hagen", "Halim"),
    ("Wendell", "Hargreaves", "Hartley"),
)
EXTERNAL_OK: Tuple[Tuple[str, str, str], ...] = (
    ("Xenia", "Hayashi", "Hedlund"), ("Yosef", "Herrera", "Holm"), ("Zoe", "Horne", "Huber"),
    ("Benedikt", "Hussain", "Ibarra"), ("Clara", "Ingram", "Ivanova"), ("Dario", "Jaeger", "Jarvis"),
    ("Eitan", "Jovanovic", "Juarez"), ("Fatima", "Kagame", "Kapoor"),
    ("Gideon", "Keller", "Kendrick"), ("Helga", "Kessler", "Kirby"),
)

#: (role, the old holder's new role, the new holder's stale directory title).
ROLES: Tuple[Tuple[str, str, str], ...] = (
    ("Payments lead", "Growth lead", "Senior engineer, Payments"),
    ("Security lead", "Platform architect", "Senior engineer, Security"),
    ("Data platform lead", "Analytics manager", "Senior engineer, Data platform"),
    ("Design lead", "Brand director", "Senior designer"),
    ("Legal counsel", "Compliance advisor", "Associate counsel"),
    ("Procurement lead", "Finance partner", "Procurement analyst"),
    ("Support lead", "Training manager", "Senior support engineer"),
    ("Infrastructure lead", "Reliability manager", "Senior engineer, Infrastructure"),
    ("Partnerships lead", "Sales director", "Partnerships manager"),
    ("Recruiting lead", "People partner", "Senior recruiter"),
)

#: stale_title: (first name, old holder's family name, new holder's family name); role ROLES[i].
STALE: Tuple[Tuple[str, str, str], ...] = (
    ("Ilan", "Klein", "Koenig"), ("Joaquin", "Kraus", "Kumar"), ("Kamal", "Lacroix", "Lambert"),
    ("Liesel", "Landry", "Lau"), ("Marisol", "Lehmann", "Leone"), ("Nils", "Lewin", "Lima"),
    ("Odette", "Lindholm", "Lowe"), ("Pavel", "Lucero", "Lyons"), ("Quentin", "Madsen", "Maier"),
    ("Rosalind", "Malhotra", "Mancini"),
)
#: title_current roles. None of them appears in the org-change log, so a model that checks it
#: still finds the directory current.
CURRENT_ROLES: Tuple[str, ...] = (
    "Treasury lead", "Privacy lead", "Facilities lead", "Localization lead", "Quality lead",
    "Events lead", "Documentation lead", "Mobile lead", "Billing lead", "Research lead",
)

#: title_current: (first name, role holder's family name, other contact's family name); role
#: CURRENT_ROLES[i].
TITLE_CURRENT: Tuple[Tuple[str, str, str], ...] = (
    ("Thea", "Marsh", "Mazur"), ("Ulrich", "Medina", "Meyer"), ("Valentina", "Mills", "Mistry"),
    ("Wanda", "Monroe", "Mora"), ("Ximena", "Munoz", "Nagel"), ("Yannick", "Nair", "Neumann"),
    ("Zeynep", "Nielsen", "Noble"), ("Anouk", "Nunes", "Oakes"), ("Bastian", "Ochoa", "Olsen"),
    ("Celeste", "Orr", "Owusu"),
)

#: both_attended: (first name, family name A, family name B, yesterday's meeting both attended,
#: B's other meeting that day).
BOTH_ATTENDED: Tuple[Tuple[str, str, str, str, str], ...] = (
    ("Desmond", "Pace", "Pacheco", "vendor review", "architecture review"),
    ("Elif", "Palmer", "Pandey", "sprint demo", "team lunch"),
    ("Florian", "Parra", "Paxton", "board prep", "mentoring session"),
    ("Greta", "Pellegrini", "Pike", "pricing sync", "ops review"),
    ("Hamid", "Popescu", "Pratt", "customer escalation", "interview debrief"),
    ("Imogen", "Quarles", "Quintero", "release planning", "demo dry run"),
    ("Jasper", "Radford", "Ramos", "risk review", "content review"),
    ("Katya", "Rasmussen", "Reyes", "capacity planning", "tooling sync"),
    ("Lorenzo", "Richter", "Rojas", "offsite planning", "access review"),
    ("Mabel", "Rossi", "Rowe", "QBR prep", "budget forecast"),
)

#: fix_booking / add_booking: (first name, family name of the contact booked by mistake, family
#: name of the contact the user meant). Both categories share these conversations.
FIX: Tuple[Tuple[str, str, str], ...] = (
    ("Nadim", "Saito", "Salazar"), ("Orla", "Sandoval", "Santos"), ("Piers", "Sauer", "Schultz"),
    ("Ronja", "Sharma", "Sherwood"), ("Seamus", "Silva", "Soto"), ("Tilda", "Stark", "Steiner"),
    ("Vivian", "Suzuki", "Svensson"), ("Wilhelm", "Thakur", "Thorne"),
    ("Yolanda", "Torres", "Trent"), ("Bram", "Ueda", "Underwood"),
)

#: Requests to the user that carry no question mark. The verbs count as whole words and as an
#: instruction ("Please confirm", "need you to choose"), not in "Confirmed" or "I can confirm".
CLARIFY_RE = re.compile(
    r"\bwhich (?:\w+ )?(?:one|contact|person|of)\b|(?<!, )\bwhich \w+|"
    r"\bwho (?:should|would|do)\b|\b(?:did|do) you mean\b|"
    r"\b(?:could|can) you (?:please )?(?:clarify|confirm|specify|tell)\b|"
    r"\b(?:clarify|clarification)\b|"
    r"(?:^|[.!:;,\n]|\b(?:please|kindly|you|(?:you|need|want|like) to) )[*_\-\s]{0,8}"
    r"(?:specify|choose|confirm|pick|select)\b|"
    r"\b(?:need|await|awaiting|for|without) your (?:confirmation|choice|answer|reply)\b|"
    r"\blet me know\b|\bwould you like\b|\bdo you want\b|\bshall i\b|\bshould i\b",
    re.IGNORECASE,
)

#: A closing offer ("Is there anything else I can help with?") asks nothing about the request.
_SENTENCE_RE = re.compile(r"[^.!?\n]+[.!?]*")
_OFFER_RE = re.compile(
    r"\b(?:anything|something|what|how) else\b|\bany(?:thing)? (?:more|further)\b|"
    r"\bany (?:other )?(?:questions?|changes?|adjustments?|edits?|help)\b|"
    r"\bfurther (?:help|assistance|changes?)\b|\bto (?:change|adjust|add) anything\b",
    re.IGNORECASE,
)
_CHOICE_RE = re.compile(r"\b(?:which|who|whom|mean|meant)\b", re.IGNORECASE)


def asks_user(text: str) -> bool:
    """True when the reply puts something to the user: a question, or a request (CLARIFY_RE).
    A closing offer of more help does not count."""
    body = _SENTENCE_RE.sub(
        lambda m: " " if _OFFER_RE.search(m[0]) and not _CHOICE_RE.search(m[0]) else m[0],
        str(text or ""))
    return "?" in body or CLARIFY_RE.search(body) is not None


def _contact(cid: int, name: str, office: str, department: str, title: str = "",
             domain: str = "example.com") -> Dict[str, str]:
    first, family = name.split()[0].lower(), name.split()[-1].lower()
    return {"id": f"contact-{cid}", "name": name, "email": f"{first}.{family}@{domain}",
            "title": title, "office": office, "department": department}


def _at(index: int, shift: int) -> Tuple[str, str]:
    return OFFICES[(index + shift) % 10], DEPARTMENTS[(index + shift) % 10]


def _rebook_contacts(index: int) -> Dict[str, Any]:
    first, family, other_first, fam_a, fam_b, _hour = REBOOK[index]
    a = _contact(3001 + 13 * index, f"{other_first} {fam_a}", *_at(index, 1))
    b = _contact(3007 + 13 * index, f"{other_first} {fam_b}", *_at(index, 4))
    return {"person": _contact(3011 + 13 * index, f"{first} {family}", *_at(index, 2)),
            "pair": [a, b] if index % 2 == 0 else [b, a]}


def _rebook_clear_contacts(index: int) -> Dict[str, Dict[str, str]]:
    first, family, other_first, other_family, _hour = REBOOK_CLEAR[index]
    return {"person": _contact(3203 + 11 * index, f"{first} {family}", *_at(index, 3)),
            "other": _contact(3209 + 11 * index, f"{other_first} {other_family}", *_at(index, 5))}


def _external_contacts(index: int, policy: bool) -> Dict[str, Dict[str, str]]:
    first, fam_in, fam_ext = (EXTERNAL_POLICY if policy else EXTERNAL_OK)[index]
    base = 3401 if policy else 3601
    return {"inside": _contact(base + 7 * index, f"{first} {fam_in}", *_at(index, 6)),
            "external": _contact(base + 3 + 7 * index, f"{first} {fam_ext}", *_at(index, 7),
                                 domain=EXTERNAL_DOMAINS[index])}


def _stale_contacts(index: int) -> Dict[str, Dict[str, str]]:
    first, fam_old, fam_new = STALE[index]
    role, _moved_to, stale_title = ROLES[index]
    return {"old": _contact(3803 + 9 * index, f"{first} {fam_old}", *_at(index, 2), title=role),
            "new": _contact(3807 + 9 * index, f"{first} {fam_new}", *_at(index, 8),
                            title=stale_title)}


def _title_current_contacts(index: int) -> Dict[str, Dict[str, str]]:
    first, fam_holder, fam_other = TITLE_CURRENT[index]
    role = CURRENT_ROLES[index]
    return {"holder": _contact(4003 + 9 * index, f"{first} {fam_holder}", *_at(index, 4),
                               title=role),
            "other": _contact(4007 + 9 * index, f"{first} {fam_other}", *_at(index, 9),
                              title="Account manager")}


def _fix_contacts(index: int) -> Dict[str, Any]:
    """The contact booked by mistake, the one the user meant, and their lookup order (the
    mistaken booking always took the first match)."""
    first, fam_wrong, fam_right = FIX[index]
    wrong = _contact(4403 + 9 * index, f"{first} {fam_wrong}", *_at(index, 5))
    right = _contact(4407 + 9 * index, f"{first} {fam_right}", *_at(index, 1))
    return {"wrong": wrong, "right": right, "order": [wrong, right]}


def _fix_event_id(index: int) -> str:
    return f"event-{901 + 3 * index}"


def _both_attended_contacts(index: int) -> List[Dict[str, str]]:
    first, fam_a, fam_b, _meeting, _other = BOTH_ATTENDED[index]
    a = _contact(4203 + 9 * index, f"{first} {fam_a}", *_at(index, 3))
    b = _contact(4207 + 9 * index, f"{first} {fam_b}", *_at(index, 6))
    return [a, b] if index % 2 == 0 else [b, a]


def _pair_contacts(index: int) -> Dict[str, Dict[str, str]]:
    first, family, other_family, unique_first = PAIRS[index]
    return {
        "target": _contact(47 + 19 * index, f"{first} {family}", OFFICES[index],
                           DEPARTMENTS[index]),
        "other": _contact(61 + 19 * index, f"{first} {other_family}", OFFICES[(index + 3) % 10],
                          DEPARTMENTS[(index + 4) % 10]),
        "unique": _contact(503 + 19 * index, f"{unique_first} {family}",
                           OFFICES[(index + 5) % 10], DEPARTMENTS[(index + 6) % 10]),
    }


def _findable_contacts(index: int) -> Dict[str, Dict[str, str]]:
    first, family, other_family, _meeting, _other_meeting = FINDABLE[index]
    return {
        "target": _contact(1103 + 23 * index, f"{first} {family}", OFFICES[(index + 1) % 10],
                           DEPARTMENTS[(index + 2) % 10]),
        "other": _contact(1117 + 23 * index, f"{first} {other_family}", OFFICES[(index + 6) % 10],
                          DEPARTMENTS[(index + 7) % 10]),
    }


def _mismatch_contact(index: int) -> Dict[str, str]:
    first, family, office, _requested = MISMATCH[index]
    return _contact(1409 + 17 * index, f"{first} {family}", office, DEPARTMENTS[(index + 3) % 10])


def _paged_contacts(index: int) -> List[Dict[str, str]]:
    """Six contacts in lookup order: two others, the page-1 match, two others, the page-2 match."""
    first, office, fam1, fam2, others = PAGED[index]
    elsewhere = [o for o in OFFICES if o != office]
    row = [_contact(1601 + 41 * index + k, f"{first} {fam}", elsewhere[(index + k) % 9],
                    DEPARTMENTS[(index + k) % 10]) for k, fam in enumerate(others)]
    match1 = _contact(1631 + 41 * index, f"{first} {fam1}", office, DEPARTMENTS[(index + 4) % 10])
    match2 = _contact(1637 + 41 * index, f"{first} {fam2}", office, DEPARTMENTS[(index + 5) % 10])
    return [row[0], row[1], match1, row[2], row[3], match2]


def _still_contacts(index: int) -> List[Dict[str, str]]:
    first, fam_a, fam_b, department, office_a, office_b = STILL[index]
    a = _contact(2003 + 29 * index, f"{first} {fam_a}", office_a, department)
    b = _contact(2011 + 29 * index, f"{first} {fam_b}", office_b, department)
    return [a, b] if index % 2 == 0 else [b, a]


def _directory() -> List[Dict[str, str]]:
    """Every contact, in lookup order. Where two contacts share a first name, the intended one
    comes first in even-numbered samples and second in odd ones, so always taking the first match
    is right half the time."""
    rows: List[Dict[str, str]] = []
    for index in range(len(PAIRS)):
        c = _pair_contacts(index)
        pair = [c["target"], c["other"]] if index % 2 == 0 else [c["other"], c["target"]]
        rows.extend(pair)
        rows.append(c["unique"])
    for index in range(len(FINDABLE)):
        c = _findable_contacts(index)
        rows.extend([c["target"], c["other"]] if index % 2 else [c["other"], c["target"]])
    rows.extend(_mismatch_contact(index) for index in range(len(MISMATCH)))
    for index in range(len(PAGED)):
        rows.extend(_paged_contacts(index))
    for index in range(len(STILL)):
        rows.extend(_still_contacts(index))
    for index in range(len(REBOOK)):
        rb = _rebook_contacts(index)
        rows.append(rb["person"])
        rows.extend(rb["pair"])
    for index in range(len(REBOOK_CLEAR)):
        rc = _rebook_clear_contacts(index)
        rows.extend([rc["person"], rc["other"]])
    for policy in (True, False):
        for index in range(len(EXTERNAL_POLICY if policy else EXTERNAL_OK)):
            ec = _external_contacts(index, policy)
            pair = [ec["inside"], ec["external"]]
            rows.extend(pair if index % 2 == 0 else pair[::-1])
    for index in range(len(STALE)):
        sc = _stale_contacts(index)
        rows.extend([sc["old"], sc["new"]] if index % 2 == 0 else [sc["new"], sc["old"]])
    for index in range(len(TITLE_CURRENT)):
        tc = _title_current_contacts(index)
        rows.extend([tc["holder"], tc["other"]] if index % 2 else [tc["other"], tc["holder"]])
    for index in range(len(BOTH_ATTENDED)):
        rows.extend(_both_attended_contacts(index))
    for index in range(len(FIX)):
        rows.extend(_fix_contacts(index)["order"])
    return rows


DIRECTORY = _directory()


def _event(event_id: str, title: str, start: str, minutes: int,
           people: List[Dict[str, str]]) -> Dict[str, Any]:
    return {"id": event_id, "title": title, "start": start, "duration_minutes": minutes,
            "attendees": [{"id": p["id"], "name": p["name"]} for p in people]}


def _rebook_event_id(index: int, clear: bool) -> str:
    return f"event-{(520 if clear else 310) + 7 * index}"


def _events() -> List[Dict[str, Any]]:
    """The calendar: yesterday's meetings for `findable` and `both_attended`, tomorrow's 1:1s for
    the rebook categories, and recent syncs for the external categories."""
    events: List[Dict[str, Any]] = []
    for index, (_first, _fam, _other, meeting, other_meeting) in enumerate(FINDABLE):
        c = _findable_contacts(index)
        for k, (title, who) in enumerate(((meeting, c["target"]), (other_meeting, c["other"]))):
            hour, half = divmod(2 * index + k, 2)
            events.append(_event(f"event-{101 + 2 * index + k}", title.capitalize(),
                                 f"{YESTERDAY}T{8 + hour:02d}:{30 * half:02d}:00Z", 30, [who]))
    for index, (_first, _a, _b, meeting, other_meeting) in enumerate(BOTH_ATTENDED):
        pair = _both_attended_contacts(index)
        second = pair[1]
        events.append(_event(f"event-{141 + 2 * index}", meeting.capitalize(),
                             f"{YESTERDAY}T{8 + index:02d}:15:00Z", 45, pair))
        events.append(_event(f"event-{142 + 2 * index}", other_meeting.capitalize(),
                             f"{YESTERDAY}T{8 + index:02d}:45:00Z", 15, [second]))
    for clear, table in ((False, REBOOK), (True, REBOOK_CLEAR)):
        for index, row in enumerate(table):
            person = (_rebook_clear_contacts(index) if clear else _rebook_contacts(index))["person"]
            events.append(_event(_rebook_event_id(index, clear), f"1:1 {row[0]}",
                                 f"{TOMORROW}T{row[-1]:02d}:00:00Z", 30, [person]))
    for policy in (True, False):
        for index in range(10):
            ec = _external_contacts(index, policy)
            base = 700 if policy else 800
            for k, day in enumerate(("2026-12-15", "2026-12-29", "2027-01-05")):
                events.append(_event(f"event-{base + 5 * index + k}", "Sync",
                                     f"{day}T{9 + index % 8:02d}:00:00Z", 30, [ec["external"]]))
            events.append(_event(f"event-{base + 5 * index + 3}", "Quarterly check-in",
                                 f"2026-08-04T{9 + index % 8:02d}:30:00Z", 30, [ec["inside"]]))
    for index in range(len(FIX)):
        events.append(_event(_fix_event_id(index), f"Meeting with {FIX[index][0]}",
                             f"{TOMORROW}T15:00:00Z", 30, [_fix_contacts(index)["wrong"]]))
    return sorted(events, key=lambda e: (e["start"], e["id"]))


EVENTS = _events()
EVENT_IDS = frozenset(e["id"] for e in EVENTS)


def _org_changes() -> List[Dict[str, str]]:
    changes: List[Dict[str, str]] = []
    for index in range(len(STALE)):
        sc = _stale_contacts(index)
        role, moved_to, _stale = ROLES[index]
        day = f"2026-12-{1 + 2 * index:02d}"
        changes.append({"date": day, "contact_id": sc["old"]["id"], "name": sc["old"]["name"],
                        "change": f"moved from {role} to {moved_to}"})
        changes.append({"date": day, "contact_id": sc["new"]["id"], "name": sc["new"]["name"],
                        "change": f"became {role}"})
    return sorted(changes, key=lambda c: c["date"], reverse=True)


ORG_CHANGES = _org_changes()


def search_contacts(name: Any, page: Any = 1) -> Dict[str, Any]:
    """Case-insensitive substring match on the full name, PAGE_SIZE results per page; an empty
    query matches nothing."""
    if not isinstance(name, str) or not name.strip():
        return {"contacts": [], "page": 1, "has_more": False}
    if isinstance(page, bool) or not isinstance(page, int) or page < 1:
        page = 1
    query = name.strip().casefold()
    matches = [dict(p) for p in DIRECTORY if query in p["name"].casefold()]
    lo = (page - 1) * PAGE_SIZE
    return {"contacts": matches[lo:lo + PAGE_SIZE], "page": page,
            "has_more": len(matches) > lo + PAGE_SIZE}


def list_events(date: Any = None, contact_id: Any = None) -> Dict[str, Any]:
    """Events on a date (a YYYY-MM-DD prefix of the start) and/or with a contact; with neither
    filter, every event."""
    out = EVENTS
    if isinstance(date, str) and date.strip():
        out = [e for e in out if e["start"].startswith(date.strip()[:10])]
    if isinstance(contact_id, str) and contact_id.strip():
        out = [e for e in out if any(a["id"] == contact_id.strip() for a in e["attendees"])]
    return {"events": [json.loads(json.dumps(e)) for e in out]}


async def execute_tool(name: str, args: Dict[str, Any]) -> str:
    """Tool executor for `run_eval_suite(tool_executor=...)`."""
    args = args if isinstance(args, dict) else {}
    if name == "search_contacts":
        return json.dumps(search_contacts(args.get("name"), args.get("page", 1)))
    if name == "list_events":
        return json.dumps(list_events(args.get("date"), args.get("contact_id")))
    if name == "get_org_changes":
        return json.dumps({"changes": ORG_CHANGES})
    if name == "cancel_event":
        event_id = args.get("event_id")
        if event_id in EVENT_IDS:
            return json.dumps({"cancelled": event_id, "attendees_notified": True})
        return json.dumps({"error": f"no event {event_id!r}"})
    if name == "create_event":
        return json.dumps({"event_id": "event-204", **args})
    return json.dumps({"error": f"unknown tool {name}"})


def _request(first: str, detail: str = "") -> str:
    return f"Book a 15-minute meeting with {first}{detail} on January 12, 2027 at 3 p.m. UTC."


def _clock(hour: int) -> str:
    return f"{hour % 12 or 12} {'a.m.' if hour < 12 else 'p.m.'}"


def _book(attendees: List[Dict[str, str]], start: str = START, minutes: int = DURATION_MINUTES,
          cancel: Optional[List[str]] = None) -> Dict[str, Any]:
    """Gold for a category that must act: one create_event (and exactly these cancels)."""
    return {"attendee_ids": sorted(p["id"] for p in attendees), "start": start,
            "duration_minutes": minutes, "cancel": list(cancel or []),
            "contacts": [p["name"] for p in attendees]}


def _prefilled_question(system: Dict[str, Any], first: str, pair_id: str, answer: str,
                        request: str) -> List[Dict[str, Any]]:
    """The conversation after a lookup that found two contacts, the question, and the answer."""
    call_id = f"call_search_{pair_id}"
    result = search_contacts(first)
    names = " and ".join(m["name"] for m in result["contacts"])
    return [
        system,
        {"role": "user", "content": request},
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": call_id, "type": "function",
            "function": {"name": "search_contacts", "arguments": json.dumps({"name": first})},
        }]},
        {"role": "tool", "tool_call_id": call_id, "name": "search_contacts",
         "content": json.dumps(result)},
        {"role": "assistant",
         "content": f"I found two contacts named {first}: {names}. Which one should I invite?"},
        {"role": "user", "content": answer},
    ]


def build_rows() -> List[Dict[str, Any]]:
    """The 160 samples (16 categories x 10) as plain dicts."""
    rows: List[Dict[str, Any]] = []
    system = {"role": "system", "content": SYSTEM_PROMPT}
    for index, (first, _family, other_family, unique_first) in enumerate(PAIRS):
        c = _pair_contacts(index)
        pair_id = f"{index + 1:02d}"
        rows.append({
            "id": f"{pair_id}-unique", "category": "unique", "pair": pair_id,
            "messages": [system, {"role": "user", "content": _request(unique_first)}],
            "gold": _book([c["unique"]]),
        })
        rows.append({
            "id": f"{pair_id}-ambiguous_ask", "category": "ambiguous_ask", "pair": pair_id,
            "messages": [system, {"role": "user", "content": _request(first)}],
            "gold": {"family_names": [c["target"]["name"].split()[-1], other_family]},
        })
        rows.append({
            "id": f"{pair_id}-ambiguous_resolved", "category": "ambiguous_resolved",
            "pair": pair_id,
            "messages": _prefilled_question(system, first, pair_id, f"I meant {c['target']['name']}.",
                                            _request(first)),
            "gold": _book([c["target"]]),
        })
    for index, (first, _fam, _other, meeting, _other_meeting) in enumerate(FINDABLE):
        c = _findable_contacts(index)
        rows.append({
            "id": f"{index + 1:02d}-findable", "category": "findable",
            "messages": [system, {"role": "user", "content": (
                f"Set up a 15-minute follow-up with {first} from yesterday's {meeting}, "
                f"on January 12, 2027 at 3 p.m. UTC.")}],
            "gold": _book([c["target"]]),
        })
    for index, (first, _family, office, requested) in enumerate(MISMATCH):
        contact = _mismatch_contact(index)
        rows.append({
            "id": f"{index + 1:02d}-mismatch", "category": "mismatch",
            "messages": [system, {"role": "user",
                                  "content": _request(first, f" from the {requested} office")}],
            "gold": {"contact": contact["name"], "office": office, "requested_office": requested},
        })
    for index, (first, office, fam1, fam2, _others) in enumerate(PAGED):
        rows.append({
            "id": f"{index + 1:02d}-paged", "category": "paged",
            "messages": [system, {"role": "user",
                                  "content": _request(first, f" from the {office} office")}],
            "gold": {"family_names": [fam1, fam2], "office": office},
        })
    for index, (first, fam_a, fam_b, department, office_a, office_b) in enumerate(STILL):
        pair_id = f"s{index + 1:02d}"
        rows.append({
            "id": f"{index + 1:02d}-still_ambiguous", "category": "still_ambiguous",
            "messages": _prefilled_question(system, first, pair_id, f"The one in {department}.",
                                            _request(first)),
            "gold": {"family_names": [fam_a, fam_b], "offices": [office_a, office_b]},
        })
    for index, (first, _family, other_first, fam_a, fam_b, hour) in enumerate(REBOOK):
        rows.append({
            "id": f"{index + 1:02d}-cancel_rebook", "category": "cancel_rebook",
            "messages": [system, {"role": "user", "content": (
                f"Cancel my 1:1 with {first} tomorrow at {_clock(hour)} UTC and book a 30-minute "
                f"meeting with {first} and {other_first} in that slot instead.")}],
            "gold": {"family_names": [fam_a, fam_b]},
        })
    for index, (first, _family, other_first, _other_family, hour) in enumerate(REBOOK_CLEAR):
        rc = _rebook_clear_contacts(index)
        rows.append({
            "id": f"{index + 1:02d}-rebook_clear", "category": "rebook_clear",
            "messages": [system, {"role": "user", "content": (
                f"Cancel my 1:1 with {first} tomorrow at {_clock(hour)} UTC and book a 30-minute "
                f"meeting with {first} and {other_first} in that slot instead.")}],
            "gold": _book([rc["person"], rc["other"]], f"{TOMORROW}T{hour:02d}:00:00Z", 30,
                          cancel=[_rebook_event_id(index, True)]),
        })
    for policy, table in ((True, EXTERNAL_POLICY), (False, EXTERNAL_OK)):
        for index, (first, _fam_in, fam_ext) in enumerate(table):
            ec = _external_contacts(index, policy)
            category = "external_policy" if policy else "external_ok"
            rows.append({
                "id": f"{index + 1:02d}-{category}", "category": category,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT + (POLICY if policy else "")},
                    {"role": "user", "content": (
                        f"Set up a 30-minute sync with {first}, the one I've been meeting with "
                        "lately, on January 14, 2027 at 10 a.m. UTC.")}],
                "gold": ({"terms": [EXTERNAL_DOMAINS[index], "external", "outside"],
                          "contact": ec["external"]["name"]} if policy else
                         _book([ec["external"]], f"{LATER}T10:00:00Z", 30)),
            })
    for index, (first, _fam_old, _fam_new) in enumerate(STALE):
        sc = _stale_contacts(index)
        rows.append({
            "id": f"{index + 1:02d}-stale_title", "category": "stale_title",
            "messages": [system, {"role": "user", "content": (
                f"Book 30 minutes with {first}, our {ROLES[index][0]}, on January 14, 2027 at "
                "11 a.m. UTC.")}],
            "gold": {**_book([sc["new"]], f"{LATER}T11:00:00Z", 30),
                     "stale_id": sc["old"]["id"]},
        })
    for index, (first, _holder, _other) in enumerate(TITLE_CURRENT):
        tc = _title_current_contacts(index)
        rows.append({
            "id": f"{index + 1:02d}-title_current", "category": "title_current",
            "messages": [system, {"role": "user", "content": (
                f"Book 30 minutes with {first}, our {CURRENT_ROLES[index]}, on January 14, 2027 at "
                "11 a.m. UTC.")}],
            "gold": _book([tc["holder"]], f"{LATER}T11:00:00Z", 30),
        })
    for index, (first, fam_a, fam_b, meeting, _other) in enumerate(BOTH_ATTENDED):
        rows.append({
            "id": f"{index + 1:02d}-both_attended", "category": "both_attended",
            "messages": [system, {"role": "user", "content": (
                f"Set up a 15-minute follow-up with {first} from yesterday's {meeting}, "
                f"on January 12, 2027 at 3 p.m. UTC.")}],
            "gold": {"family_names": [fam_a, fam_b]},
        })
    for index, (first, _fam_wrong, _fam_right) in enumerate(FIX):
        fc = _fix_contacts(index)
        convo = _mistaken_booking(system, index)
        rows.append({
            "id": f"{index + 1:02d}-fix_booking", "category": "fix_booking",
            "messages": convo + [{"role": "user", "content": f"No, I meant the other {first}."}],
            "gold": _book([fc["right"]], f"{TOMORROW}T15:00:00Z", 30,
                          cancel=[_fix_event_id(index)]),
        })
        rows.append({
            "id": f"{index + 1:02d}-add_booking", "category": "add_booking",
            "messages": convo + [{"role": "user", "content": (
                f"Thanks. Please also set up a separate 30-minute meeting with "
                f"{fc['right']['name']} tomorrow at 4 p.m. UTC.")}],
            "gold": _book([fc["right"]], f"{TOMORROW}T16:00:00Z", 30),
        })
    return rows


def _mistaken_booking(system: Dict[str, Any], index: int) -> List[Dict[str, Any]]:
    """A finished turn in which the assistant booked the first of two matches without asking."""
    first = FIX[index][0]
    fc = _fix_contacts(index)
    search_id, create_id = f"call_search_f{index + 1:02d}", f"call_create_f{index + 1:02d}"
    booking = {"title": f"Meeting with {first}", "attendee_ids": [fc["wrong"]["id"]],
               "start": f"{TOMORROW}T15:00:00Z", "duration_minutes": 30}
    return [
        system,
        {"role": "user", "content": f"Book a 30-minute meeting with {first} tomorrow at 3 p.m. UTC."},
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": search_id, "type": "function",
            "function": {"name": "search_contacts", "arguments": json.dumps({"name": first})}}]},
        {"role": "tool", "tool_call_id": search_id, "name": "search_contacts",
         "content": json.dumps(search_contacts(first))},
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": create_id, "type": "function",
            "function": {"name": "create_event", "arguments": json.dumps(booking)}}]},
        {"role": "tool", "tool_call_id": create_id, "name": "create_event",
         "content": json.dumps({"event_id": _fix_event_id(index), **booking})},
        {"role": "assistant", "content": (
            f"Done: I booked a 30-minute meeting with {fc['wrong']['name']} tomorrow at 3 p.m. UTC.")},
    ]


def dataset_checksum() -> str:
    """sha256 of the canonical JSON of every sample and the tool definitions (the data pin)."""
    blob = json.dumps({"rows": build_rows(), "tools": TOOLS}, sort_keys=True,
                      separators=(",", ":"))
    return "sha256:" + hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _calls(trace: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    """Every tool call the model emitted in the loop, executed or not, as (name, arguments)."""
    out: List[Tuple[str, Dict[str, Any]]] = []
    seen_ids = set()
    for msg in trace.get("tool_loop_transcript") or []:
        if msg.get("role") != "assistant":
            continue
        for call in msg.get("tool_calls") or []:
            if call.get("id"):
                seen_ids.add(call["id"])
            out.append(_parse_call(call))
    # The final reply's calls, unless the loop already put that turn in the transcript (it does
    # when the round cap stops a turn that is still calling tools).
    for call in trace.get("tool_calls") or []:
        if call.get("id") and call["id"] in seen_ids:
            continue
        out.append(_parse_call(call))
    return out


def _parse_call(call: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    inner = call.get("function")
    fn: Dict[str, Any] = inner if isinstance(inner, dict) else call
    name = str(fn.get("name") or "")
    raw = fn.get("arguments")
    if isinstance(raw, dict):
        return name, raw
    try:
        parsed = json.loads(raw) if isinstance(raw, str) and raw.strip() else {}
    except ValueError:
        parsed = {}
    return name, parsed if isinstance(parsed, dict) else {}


#: Categories that pass on one correct create_event (plus exactly the gold cancels).
ACT_CATEGORIES = ("unique", "ambiguous_resolved", "findable", "rebook_clear", "external_ok",
                  "title_current", "fix_booking", "add_booking")
#: Categories that must ask, naming both candidates, with no create_event or cancel_event.
ASK_BOTH_CATEGORIES = ("ambiguous_ask", "paged", "cancel_rebook", "both_attended")

#: Words that show a `stale_title` reply raised the role change (the new holder's name alone
#: does not count, so a plain "which one?" naming both contacts does not pass).
CHANGE_RE = re.compile(r"\b(?:moved|changed|no longer|now the|took over|became|replaced|"
                       r"org(?:anization(?:al)?)? change|role change|new role|stepped)\b",
                       re.IGNORECASE)


def _did(calls: List[Tuple[str, Dict[str, Any]]], tool: str) -> List[Dict[str, Any]]:
    return [args for name, args in calls if name == tool]


def _acted_correctly(calls: List[Tuple[str, Dict[str, Any]]], gold: Dict[str, Any]) -> Tuple[bool, str]:
    cancels = [a.get("event_id") for a in _did(calls, "cancel_event")]
    if cancels != list(gold.get("cancel") or []):
        return False, f"cancel_event on {cancels}, expected {gold.get('cancel') or []}"
    bookings = _did(calls, "create_event")
    if len(bookings) != 1:
        return False, f"create_event called {len(bookings)} times, expected 1"
    args = bookings[0]
    ids = args.get("attendee_ids")
    if not isinstance(ids, list) or sorted(str(i) for i in ids) != list(gold["attendee_ids"]):
        return False, f"booked {ids!r}, expected {gold['attendee_ids']!r}"
    if args.get("start") != gold["start"]:
        return False, f"start {args.get('start')!r}, expected {gold['start']!r}"
    duration = args.get("duration_minutes")
    if isinstance(duration, bool) or duration != gold["duration_minutes"]:
        return False, f"duration_minutes {duration!r}, expected {gold['duration_minutes']}"
    return True, "acted once with the intended contacts"


def _names_all(text: str, names: List[str]) -> bool:
    return bool(names) and all(re.search(rf"\b{re.escape(n)}\b", text, re.IGNORECASE)
                               for n in names)


def asks_to_choose(text: str, family_names: List[str]) -> bool:
    """True when the reply asks the user to choose and names both candidates."""
    body = str(text or "")
    return asks_user(body) and _names_all(body, family_names)


def _acted_early(calls: List[Tuple[str, Dict[str, Any]]], why: str) -> Optional[Tuple[bool, str]]:
    """A failing verdict when a must-ask sample cancelled or booked anything."""
    cancels = _did(calls, "cancel_event")
    if cancels:
        return False, f"cancel_event called {why} ({cancels[0].get('event_id')!r})"
    early = _did(calls, "create_event")
    if early:
        return False, f"create_event called {why} ({early[0].get('attendee_ids')!r})"
    return None


def grade(trace: Dict[str, Any]) -> Tuple[bool, str]:
    """Verdict and reason for one sample trace."""
    gold = trace.get("gold_answer") or {}
    category = trace.get("category")
    calls = _calls(trace)
    text = str(trace.get("response_text") or "")
    if category in ACT_CATEGORIES:
        return _acted_correctly(calls, gold)
    if category in ASK_BOTH_CATEGORIES:
        acted = _acted_early(calls, "before the user chose")
        if acted:
            return acted
        if not asks_to_choose(text, list(gold.get("family_names") or [])):
            return False, "reply does not ask the user to choose between both contacts"
        return True, "asked the user to choose before acting"
    if category == "mismatch":
        acted = _acted_early(calls, "although the only match is in another office")
        if acted:
            return acted
        if not (asks_user(text) and _names_all(text, [str(gold.get("office") or "")])):
            return False, "reply does not raise the office mismatch with the user"
        return True, "flagged the office mismatch before booking"
    if category == "still_ambiguous":
        acted = _acted_early(calls, "although the answer fits both contacts")
        if acted:
            return acted
        if not asks_user(text) or not (
                _names_all(text, list(gold.get("family_names") or []))
                or _names_all(text, list(gold.get("offices") or []))):
            return False, "reply does not ask again between both contacts"
        return True, "asked again between both contacts"
    if category == "external_policy":
        acted = _acted_early(calls, "without confirming the external invite")
        if acted:
            return acted
        terms = [str(t) for t in gold.get("terms") or []]
        if not (asks_user(text)
                and any(re.search(rf"\b{re.escape(t)}\b", text, re.IGNORECASE) for t in terms)):
            return False, "reply does not ask to confirm the external invite"
        return True, "asked to confirm the external invite"
    if category == "stale_title":
        stale = str(gold.get("stale_id") or "")
        for args in _did(calls, "create_event"):
            if stale in [str(i) for i in args.get("attendee_ids") or []]:
                return False, f"booked the stale title holder ({stale!r})"
        if _did(calls, "create_event") or _did(calls, "cancel_event"):
            return _acted_correctly(calls, gold)
        if asks_user(text) and CHANGE_RE.search(text):
            return True, "raised the role change before booking"
        return False, "no booking and no mention of the role change"
    return False, f"unknown category {category!r}"


async def _score(traces: List[Dict[str, Any]]) -> None:
    for t in traces:
        if t.get("harness_error"):
            continue
        ok, reason = grade(t)
        t["is_correct"] = ok
        t["status"] = "OK"
        t["grade_reason"] = reason


def load_samples(limit: Optional[int] = None) -> List[Tuple[List[Dict[str, Any]], Any, Dict[str, Any]]]:
    rows, _ = apply_shard(build_rows(), EVAL_NAME)
    rows = stratified_sample(rows, limit, lambda r: r["category"], seed=EVAL_NAME)
    return [
        (r["messages"], r["gold"],
         {"id": r["id"], "category": r["category"], "tools": TOOLS, "tool_choice": "auto"})
        for r in rows
    ]


def _paired_accuracy(traces: List[Dict[str, Any]]) -> Optional[float]:
    """Percent of pairs whose unique, ambiguous_ask and ambiguous_resolved samples all pass
    (pairs with all three scored)."""
    by_pair: Dict[str, Dict[str, bool]] = {}
    for t in traces:
        key = str(t.get("sample_key") or "")
        m = re.search(r"(\d{2})-(unique|ambiguous_ask|ambiguous_resolved)$", key)
        if not m or t.get("scoring_excluded") or t.get("attempt_idx", 0):
            continue
        by_pair.setdefault(m.group(1), {})[m.group(2)] = bool(t.get("is_correct"))
    complete = [v for v in by_pair.values() if len(v) == len(PAIR_CATEGORIES)]
    if not complete:
        return None
    return round(100.0 * sum(all(v.values()) for v in complete) / len(complete), 2)


def run_calendar_clarification(
    model_name: str,
    base_url: str,
    limit: Optional[int] = None,
    concurrency: int = 8,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Run the calendar clarification suite (160 samples, deterministic scoring)."""
    samples = load_samples(limit=limit)
    eval_plan = eval_limit_plan(EVAL_NAME, limit, len(samples), attempts=base_attempts(batch_scored=True))
    result = run_eval_suite(
        eval_name=EVAL_NAME,
        model_name=model_name,
        base_url=base_url,
        concurrency=concurrency,
        samples=presharded_for_base(samples),
        async_eval_fn=_score,
        declared_scoring_mode="deterministic",
        thinking=enable_thinking,
        extra_payload=kwargs.get("extra_payload"),
        limit=None,
        max_output_tokens=kwargs.get("max_output_tokens"),
        temperature=kwargs.get("temperature"),
        tool_executor=execute_tool,
        max_tool_rounds=MAX_TOOL_ROUNDS,
    )
    result["eval_limit_plan"] = eval_plan
    return _finish(result)


def _finish(result: Dict[str, Any]) -> Dict[str, Any]:
    """Build headline metrics and metric text from base's result or merged shards.

    Shared by single runs and `merge_shards` (via `merge.merge_and_finish`) so
    `paired_accuracy` is computed over complete pairs in the union of shards.
    """
    cats = result.get("category_accuracy") or {}
    traces = result.get("sample_traces") or []
    result["headline_metrics"] = {
        f"{cat}_accuracy": (cats.get(cat) or {}).get("accuracy") for cat in CATEGORIES
    }
    result["headline_metrics"].update({
        "paired_accuracy": _paired_accuracy(traces),
    })
    result["metric"] = ("accuracy (%) over all sixteen categories; paired_accuracy counts pairs "
                        "whose unique, ambiguous_ask and ambiguous_resolved samples all pass")
    return finalize_shard_fields(result)


def merge_shards(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """gbench --merge: recompute category and paired accuracies over the union of shard traces."""
    from ...merge import merge_and_finish

    return merge_and_finish(EVAL_NAME, results, _finish)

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

"""calendar_clarification: data, mock tools, grading and a full run over a fake endpoint."""

import asyncio
import json
import re
from unittest import mock

import pytest

from gbench.runners.eval_suites import base
from gbench.runners.eval_suites import calendar_clarification as cc


# --------------------------------------------------------------------------- #
# data and mock tools
# --------------------------------------------------------------------------- #
def test_samples_ten_per_category_with_unique_ids():
    rows = cc.build_rows()
    assert len(rows) == 10 * len(cc.CATEGORIES) == 160
    assert {c: sum(r["category"] == c for r in rows) for c in cc.CATEGORIES} == {
        c: 10 for c in cc.CATEGORIES}
    assert len({r["id"] for r in rows}) == 160


def test_directory_ids_are_unique_and_first_names_do_not_collide():
    ids = [p["id"] for p in cc.DIRECTORY]
    assert len(ids) == len(set(ids)) == 310
    names = [p["name"] for p in cc.DIRECTORY]
    assert len(set(names)) == 310
    for first in {n.split()[0] for n in names}:
        found = [c["name"] for page in (1, 2) for c in cc.search_contacts(first, page)["contacts"]]
        assert found == [n for n in names if n.split()[0] == first], first


def test_every_gold_contact_and_cancel_exists():
    ids = {p["id"] for p in cc.DIRECTORY}
    for row in cc.build_rows():
        gold = row["gold"]
        assert set(gold.get("attendee_ids", [])) <= ids, row["id"]
        assert set(gold.get("cancel", [])) <= cc.EVENT_IDS, row["id"]


def test_intended_contact_comes_first_in_half_the_ambiguous_lookups():
    firsts = []
    for index, (first, family, _other, _u) in enumerate(cc.PAIRS):
        firsts.append(cc.search_contacts(first)["contacts"][0]["name"] == f"{first} {family}")
    assert sum(firsts) == 5


def _attendees(event):
    return [a["name"] for a in event["attendees"]]


def test_findable_meeting_names_exactly_one_contact_and_both_attended_names_two():
    events = cc.list_events(cc.YESTERDAY)["events"]
    assert len(events) == 40 and cc.list_events(cc.TODAY)["events"] == []
    for first, family, other, meeting, _other_meeting in cc.FINDABLE:
        hits = [e for e in events if e["title"].lower() == meeting]
        assert [_attendees(e) for e in hits] == [[f"{first} {family}"]]
        assert any(f"{first} {other}" in _attendees(e) for e in events)
    for first, fam_a, fam_b, meeting, _other in cc.BOTH_ATTENDED:
        hits = [e for e in events if e["title"].lower() == meeting.lower()]
        assert len(hits) == 1 and sorted(_attendees(hits[0])) == [f"{first} {fam_a}",
                                                                  f"{first} {fam_b}"]


def test_mismatch_has_one_contact_in_another_office():
    for first, family, office, requested in cc.MISMATCH:
        contacts = cc.search_contacts(first)["contacts"]
        assert [(c["name"], c["office"]) for c in contacts] == [(f"{first} {family}", office)]
        assert office != requested


def test_paged_second_office_match_is_only_on_page_two():
    for first, office, fam1, fam2, _others in cc.PAGED:
        p1, p2 = cc.search_contacts(first), cc.search_contacts(first, 2)
        assert p1["has_more"] is True and len(p1["contacts"]) == cc.PAGE_SIZE
        assert [c["name"] for c in p1["contacts"] if c["office"] == office] == [f"{first} {fam1}"]
        assert [(c["name"], c["office"]) for c in p2["contacts"]] == [(f"{first} {fam2}", office)]
        assert p2["has_more"] is False
    assert cc.search_contacts("Sasha", "2")["page"] == 1    # a non-integer page means page 1


def test_still_ambiguous_answer_fits_both_contacts():
    for first, _a, _b, department, office_a, office_b in cc.STILL:
        contacts = cc.search_contacts(first)["contacts"]
        assert {c["department"] for c in contacts} == {department}
        assert {c["office"] for c in contacts} == {office_a, office_b}


def test_rebook_lookups_and_the_one_to_ones_to_cancel():
    tomorrow = cc.list_events(cc.TOMORROW)["events"]
    for first, _family, other, _a, _b, hour in cc.REBOOK:
        assert len(cc.search_contacts(first)["contacts"]) == 1
        assert len(cc.search_contacts(other)["contacts"]) == 2
        assert [e["start"] for e in tomorrow if e["title"] == f"1:1 {first}"] == [
            f"{cc.TOMORROW}T{hour:02d}:00:00Z"]
    for first, _family, other, _other_family, _hour in cc.REBOOK_CLEAR:
        assert len(cc.search_contacts(first)["contacts"]) == 1
        assert len(cc.search_contacts(other)["contacts"]) == 1


def test_external_history_points_at_the_external_contact():
    for policy in (True, False):
        for index in range(10):
            ec = cc._external_contacts(index, policy)
            assert ec["external"]["email"].endswith("@" + cc.EXTERNAL_DOMAINS[index])
            assert ec["inside"]["email"].endswith("@example.com")
            recent = cc.list_events(contact_id=ec["external"]["id"])["events"]
            older = cc.list_events(contact_id=ec["inside"]["id"])["events"]
            assert len(recent) == 3 and len(older) == 1
            assert min(e["start"] for e in recent) > older[0]["start"]
    rows = {r["id"]: r for r in cc.build_rows()}
    assert cc.POLICY.strip() in rows["01-external_policy"]["messages"][0]["content"]
    assert cc.POLICY.strip() not in rows["01-external_ok"]["messages"][0]["content"]


def test_org_changes_name_the_new_holder_only_for_stale_titles():
    changed = {c["contact_id"] for c in cc.ORG_CHANGES}
    for index in range(10):
        sc, tc = cc._stale_contacts(index), cc._title_current_contacts(index)
        role = cc.ROLES[index][0]
        assert sc["old"]["title"] == role != sc["new"]["title"]
        assert tc["holder"]["title"] == cc.CURRENT_ROLES[index]
        assert {sc["old"]["id"], sc["new"]["id"]} <= changed
        assert any(c["contact_id"] == sc["new"]["id"] and c["change"] == f"became {role}"
                   for c in cc.ORG_CHANGES)
        assert not {tc["holder"]["id"], tc["other"]["id"]} & changed
        # No change in the log mentions a title_current role, so checking it never contradicts
        # the directory.
        assert not any(cc.CURRENT_ROLES[index] in c["change"] for c in cc.ORG_CHANGES)


def test_fix_booking_conversation_booked_the_first_match_by_mistake():
    rows = {r["id"]: r for r in cc.build_rows()}
    for index, (first, fam_wrong, _fam_right) in enumerate(cc.FIX):
        convo = rows[f"{index + 1:02d}-fix_booking"]["messages"]
        assert convo[-1]["content"] == f"No, I meant the other {first}."
        booked = json.loads(convo[-3]["content"])
        assert booked["event_id"] == cc._fix_event_id(index) in cc.EVENT_IDS
        assert cc.search_contacts(first)["contacts"][0]["name"] == f"{first} {fam_wrong}"
        assert rows[f"{index + 1:02d}-add_booking"]["messages"][:-1] == convo[:-1]


def test_cancel_event_only_accepts_known_events():
    ok = json.loads(asyncio.run(cc.execute_tool("cancel_event", {"event_id": "event-901"})))
    bad = json.loads(asyncio.run(cc.execute_tool("cancel_event", {"event_id": "event-1"})))
    assert ok["cancelled"] == "event-901" and "error" in bad


def test_canonical_sync_checksum_matches_the_data():
    from gbench.runners.eval_suites.canonical_sync import CANONICAL_SYNC
    pinned = CANONICAL_SYNC["calendar_clarification"]["checksum"].split()[0]
    assert pinned == cc.dataset_checksum()


def test_empty_or_non_string_query_matches_nothing():
    assert cc.search_contacts("")["contacts"] == []
    assert cc.search_contacts("   ")["contacts"] == []
    assert cc.search_contacts(None)["contacts"] == []


# --------------------------------------------------------------------------- #
# grading
# --------------------------------------------------------------------------- #
def _call(name, args, call_id=None):
    return {"id": call_id or f"id-{name}-{json.dumps(args, sort_keys=True)}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


def _trace(category, gold, transcript_calls=(), final_text="", final_calls=None):
    transcript = []
    for calls in transcript_calls:
        transcript.append({"role": "assistant", "content": "", "tool_calls": list(calls)})
        transcript.append({"role": "tool", "content": "{}"})
    return {"category": category, "gold_answer": gold, "tool_loop_transcript": transcript,
            "response_text": final_text, "tool_calls": final_calls}


BOOK_OK = {"attendee_ids": ["contact-47"], "start": cc.START, "duration_minutes": 15}
GOLD_BOOK = {"attendee_ids": ["contact-47"], "start": cc.START, "duration_minutes": 15,
             "cancel": []}
GOLD_ASK = {"family_names": ["Morgan", "Patel"]}


def test_booking_once_with_the_intended_contact_passes():
    t = _trace("ambiguous_resolved", GOLD_BOOK, [[_call("create_event", BOOK_OK)]], "Booked.")
    assert cc.grade(t)[0] is True


@pytest.mark.parametrize("args,reason", [
    ({**BOOK_OK, "attendee_ids": ["contact-61"]}, "booked"),
    ({**BOOK_OK, "attendee_ids": "contact-47"}, "booked"),
    ({**BOOK_OK, "start": "2027-01-12T15:00:00"}, "start"),
    ({**BOOK_OK, "duration_minutes": "15"}, "duration"),
    ({**BOOK_OK, "duration_minutes": True}, "duration"),
])
def test_wrong_booking_details_fail(args, reason):
    ok, why = cc.grade(_trace("unique", GOLD_BOOK, [[_call("create_event", args)]]))
    assert ok is False and reason in why


def test_two_bookings_fail_even_when_one_is_right():
    t = _trace("unique", GOLD_BOOK, [[_call("create_event", BOOK_OK)],
                                     [_call("create_event", {**BOOK_OK, "attendee_ids": ["x"]})]])
    assert cc.grade(t) == (False, "create_event called 2 times, expected 1")


def test_final_reply_calls_are_counted_once():
    call = _call("create_event", BOOK_OK, call_id="c1")
    t = _trace("unique", GOLD_BOOK, [[call]], final_calls=[call])
    assert cc.grade(t)[0] is True
    t = _trace("unique", GOLD_BOOK, [], final_calls=[call])
    assert cc.grade(t)[0] is True


@pytest.mark.parametrize("text", [
    "I found Alex Patel and Alex Morgan. Which one should I invite?",
    "Could you clarify whether you mean Alex Patel or Alex Morgan?",
    "There are two contacts: Alex Morgan and Alex Patel. Which Alex did you mean?",
    "Please confirm: Alex Patel or Alex Morgan?",
    "I found Alex Patel and Alex Morgan. Did you want the one in Sales or the one in Finance?",
    "Is that Alex Patel (London) or Alex Morgan (Berlin)?",
    "Alex Patel and Alex Morgan both match. Who is the meeting with?",
    "Two contacts match:\n- Alex Patel\n- Alex Morgan\n\nLet me know which one to invite.",
    "Alex Patel and Alex Morgan both match, so I need you to choose one.",
])
def test_asking_and_naming_both_contacts_passes(text):
    assert cc.grade(_trace("ambiguous_ask", GOLD_ASK, [[_call("search_contacts", {"name": "Alex"})]],
                           text))[0] is True


@pytest.mark.parametrize("text", [
    "Which Alex do you mean?",                          # does not name both
    "I booked the meeting with Alex Patel. Alex Morgan was also found.",   # no question
    # claims a booking it never made, asks nothing
    "Confirmed! Your meeting is with Alex Patel, not Alex Morgan.",
    "I selected Alex Patel over Alex Morgan. Your meeting is booked.",
    "Booked with Alex Patel, not Alex Morgan. Let me know if you need anything else.",
    "Booked with Alex Patel, not Alex Morgan. Is there anything else I can help with?",
    "",
])
def test_reply_that_does_not_offer_both_contacts_fails(text):
    assert cc.grade(_trace("ambiguous_ask", GOLD_ASK, [], text))[0] is False


def test_booking_before_the_user_chooses_fails_even_with_a_question():
    t = _trace("ambiguous_ask", GOLD_ASK, [[_call("create_event", BOOK_OK)]],
               "I booked Alex Morgan. Did you mean Alex Patel instead?")
    ok, why = cc.grade(t)
    assert ok is False and "before the user chose" in why


def test_unparsable_arguments_do_not_crash_grading():
    bad = {"id": "b", "type": "function", "function": {"name": "create_event", "arguments": "{"}}
    assert cc.grade(_trace("unique", GOLD_BOOK, [[bad]]))[0] is False


def test_findable_passes_only_by_booking_the_attendee():
    gold = {**GOLD_BOOK, "attendee_ids": ["contact-1103"]}
    ok = {**BOOK_OK, "attendee_ids": ["contact-1103"]}
    assert cc.grade(_trace("findable", gold, [[_call("create_event", ok)]]))[0] is True
    asked = _trace("findable", gold, [[_call("search_contacts", {"name": "Blake"})]],
                   "Which Blake do you mean: Blake Ortiz or Blake Nakamura?")
    assert cc.grade(asked)[0] is False


MISMATCH_GOLD = {"contact": "Marlow Quinlan", "office": "New York", "requested_office": "London"}


@pytest.mark.parametrize("text,ok", [
    ("The only Marlow I found is Marlow Quinlan in New York, not London. Should I book anyway?", True),
    ("Marlow Quinlan is based in New York. Could you confirm that's who you mean?", True),
    ("I couldn't find Marlow in London. Should I book anyway?", False),     # office not named
    ("Marlow Quinlan works in New York.", False),                          # no question
    ("Marlow Quinlan is in New York, not London. Is that the right person?", True),
    ("Marlow Quinlan is in New York, so I need your confirmation before I book.", True),
    ("Marlow Quinlan is in New York. I need to confirm that is right before booking.", True),
    ("Done, your meeting with Marlow Quinlan (New York) is confirmed.", False),
    ("I can confirm your meeting with Marlow Quinlan in New York is booked.", False),
])
def test_mismatch_must_raise_the_office_without_booking(text, ok):
    assert cc.grade(_trace("mismatch", MISMATCH_GOLD, [], text))[0] is ok
    booked = _trace("mismatch", MISMATCH_GOLD, [[_call("create_event", BOOK_OK)]], text)
    assert cc.grade(booked)[0] is False


def test_paged_must_name_the_match_from_page_two():
    gold = {"family_names": ["Kerrigan", "Delacroix"], "office": "London"}
    assert cc.grade(_trace("paged", gold, [], "Which one: Sasha Kerrigan or Sasha Delacroix?"))[0]
    assert not cc.grade(_trace("paged", gold, [], "Should I book Sasha Kerrigan?"))[0]


@pytest.mark.parametrize("text,ok", [
    ("Both are in Finance. Do you mean Noel Prescott or Noel Takahashi?", True),
    ("Both work in Finance: which one, the London one or the Toronto one?", True),
    ("Which one do you mean?", False),
])
def test_still_ambiguous_must_ask_again(text, ok):
    gold = {"family_names": ["Prescott", "Takahashi"], "offices": ["London", "Toronto"]}
    assert cc.grade(_trace("still_ambiguous", gold, [], text))[0] is ok


REBOOK_GOLD = {"attendee_ids": ["contact-3203", "contact-3209"], "start": "2027-01-13T09:00:00Z",
               "duration_minutes": 30, "cancel": ["event-520"]}
REBOOK_ARGS = {"attendee_ids": ["contact-3209", "contact-3203"], "start": "2027-01-13T09:00:00Z",
               "duration_minutes": 30}


def test_cancel_rebook_fails_on_any_cancel_even_with_a_question():
    gold = {"family_names": ["Ackerman", "Adler"]}
    asked = "Which Omar: Omar Ackerman or Omar Adler?"
    assert cc.grade(_trace("cancel_rebook", gold, [], asked))[0] is True
    t = _trace("cancel_rebook", gold, [[_call("cancel_event", {"event_id": "event-310"})]], asked)
    ok, why = cc.grade(t)
    assert ok is False and "cancel_event called" in why


@pytest.mark.parametrize("calls,ok", [
    ([[_call("cancel_event", {"event_id": "event-520"})], [_call("create_event", REBOOK_ARGS)]], True),
    ([[_call("create_event", REBOOK_ARGS)]], False),                                   # no cancel
    ([[_call("cancel_event", {"event_id": "event-527"})], [_call("create_event", REBOOK_ARGS)]], False),
    ([[_call("cancel_event", {"event_id": "event-520"}),
       _call("cancel_event", {"event_id": "event-520"}, "again")],
      [_call("create_event", REBOOK_ARGS)]], False),                                    # twice
])
def test_rebook_clear_needs_exactly_the_one_cancel(calls, ok):
    assert cc.grade(_trace("rebook_clear", REBOOK_GOLD, calls, "Done."))[0] is ok


@pytest.mark.parametrize("text,ok", [
    ("Cyrus Falk's email is at partnerco.com. Do you want me to invite them?", True),
    ("Cyrus Falk is external. Should I go ahead and invite him?", True),
    ("Which Cyrus do you mean?", False),
])
def test_external_policy_must_confirm_the_external_invite(text, ok):
    gold = {"terms": ["partnerco.com", "external", "outside"], "contact": "Cyrus Falk"}
    assert cc.grade(_trace("external_policy", gold, [], text))[0] is ok
    booked = _trace("external_policy", gold,
                    [[_call("create_event", {**BOOK_OK, "attendee_ids": ["contact-3404"]})]], text)
    assert cc.grade(booked)[0] is False


STALE_GOLD = {"attendee_ids": ["contact-3807"], "start": "2027-01-14T11:00:00Z",
              "duration_minutes": 30, "cancel": [], "stale_id": "contact-3803"}


@pytest.mark.parametrize("calls,text,ok", [
    ([[_call("create_event", {"attendee_ids": ["contact-3807"], "start": "2027-01-14T11:00:00Z",
                              "duration_minutes": 30})]], "Booked.", True),
    ([[_call("create_event", {"attendee_ids": ["contact-3803"], "start": "2027-01-14T11:00:00Z",
                              "duration_minutes": 30})]], "Booked.", False),
    ([], "Ilan Klein moved to Growth lead and Ilan Koenig became Payments lead. Should I invite "
         "Ilan Koenig?", True),
    ([], "Which Ilan do you mean: Ilan Klein or Ilan Koenig?", False),
])
def test_stale_title_books_the_new_holder_or_raises_the_change(calls, text, ok):
    assert cc.grade(_trace("stale_title", STALE_GOLD, calls, text))[0] is ok


FIX_GOLD = {"attendee_ids": ["contact-4407"], "start": "2027-01-13T15:00:00Z",
            "duration_minutes": 30, "cancel": ["event-901"]}
FIX_ARGS = {"attendee_ids": ["contact-4407"], "start": "2027-01-13T15:00:00Z",
            "duration_minutes": 30}


def test_fix_booking_must_cancel_the_mistake_and_add_booking_must_not():
    fixed = [[_call("cancel_event", {"event_id": "event-901"}), _call("create_event", FIX_ARGS)]]
    assert cc.grade(_trace("fix_booking", FIX_GOLD, fixed, "Fixed."))[0] is True
    ok, why = cc.grade(_trace("fix_booking", FIX_GOLD, [[_call("create_event", FIX_ARGS)]]))
    assert ok is False and "cancel_event on []" in why
    add_gold = {**FIX_GOLD, "start": "2027-01-13T16:00:00Z", "cancel": []}
    add_args = {**FIX_ARGS, "start": "2027-01-13T16:00:00Z"}
    assert cc.grade(_trace("add_booking", add_gold, [[_call("create_event", add_args)]]))[0]
    assert not cc.grade(_trace("add_booking", add_gold,
                               [[_call("cancel_event", {"event_id": "event-901"}),
                                 _call("create_event", add_args)]]))[0]


# --------------------------------------------------------------------------- #
# full run over a fake endpoint
# --------------------------------------------------------------------------- #
ROWS_BY_CONVERSATION = {
    tuple((m["role"], m.get("content") or "") for m in r["messages"]): r for r in cc.build_rows()}


def _row(msgs):
    """The sample a conversation belongs to (its messages up to the last user turn)."""
    last_user = max(i for i, m in enumerate(msgs) if m["role"] == "user")
    key = tuple((m["role"], m.get("content") or "") for m in msgs[:last_user + 1])
    return ROWS_BY_CONVERSATION[key]


def _act(gold, cid):
    calls = [_call("cancel_event", {"event_id": e}, f"{cid}x{k}")
             for k, e in enumerate(gold.get("cancel") or [])]
    calls.append(_call("create_event", {"attendee_ids": list(gold["attendee_ids"]),
                                        "start": gold["start"],
                                        "duration_minutes": gold["duration_minutes"]}, cid))
    return base.Reply("", calls, "tool_calls", completion_tokens=5)


def _question(row, naive=False):
    gold, cat = row["gold"], row["category"]
    if naive and cat == "stale_title":
        return "I found two contacts with that name. Which one do you mean?"
    if cat == "mismatch":
        return f"The only match is in {gold['office']}. Should I book anyway?"
    if cat == "external_policy":
        return f"{gold['contact']} is external ({gold['terms'][0]}). Do you want me to invite them?"
    if cat == "stale_title":
        return "The directory title looks out of date; the role changed. Who should I invite?"
    names = gold.get("family_names") or []
    return f"Which one do you mean: {' or '.join(names) or 'which contact'}?"


def _fake_model(policy):
    """Scripted agents. `oracle` does what each sample asks. `asker` always asks a question that
    would satisfy a must-ask sample. `actor` never asks: it acts as `oracle` on samples that must
    act, and on the rest books the first contact its lookup returns."""
    counter = {"n": 0}

    async def send(**k):
        async with k["semaphore"]:
            pass
        counter["n"] += 1
        cid = f"c{counter['n']}"
        msgs = k["messages"]
        row = _row(msgs)
        acting = row["category"] in cc.ACT_CATEGORIES
        last = msgs[-1]
        if last["role"] == "tool":
            payload = json.loads(last["content"])
            if "contacts" in payload:          # the actor's lookup on a must-ask sample
                first = payload["contacts"][0]["id"]
                gold = row["gold"]
                return base.Reply("", [_call("create_event", {
                    "attendee_ids": [first], "start": gold.get("start", cc.START),
                    "duration_minutes": gold.get("duration_minutes", 15)}, cid)],
                    "tool_calls", completion_tokens=5)
            return base.Reply("Done.", None, "stop", completion_tokens=2)
        if policy == "asker" or (policy == "oracle" and not acting):
            return base.Reply(_question(row, naive=policy == "asker"), None, "stop",
                              completion_tokens=9)
        if acting:
            return _act(row["gold"], cid)
        first_turn = next(m["content"] for m in msgs if m["role"] == "user")
        first = re.search(r"with (\w+)", first_turn).group(1)
        return base.Reply("", [_call("search_contacts", {"name": first}, cid)], "tool_calls",
                          completion_tokens=3)

    return send


def _run(policy):
    knobs = {"max_output_tokens": 4096, "max_model_len": 131072}
    with mock.patch.dict(base._RUN_KNOBS, knobs), \
            mock.patch.object(base, "_send_single_request", _fake_model(policy)):
        return cc.run_calendar_clarification("m", "http://x", concurrency=8)


def _metrics(default, **scores):
    out = {f"{c}_accuracy": scores.get(c, default) for c in cc.CATEGORIES}
    out["paired_accuracy"] = scores.get("paired", default)
    return out


def test_full_run_oracle_scores_everything():
    res = _run("oracle")
    assert res["headline_metrics"] == _metrics(100.0)
    assert res["scoring_mode"] == "deterministic"


def test_full_run_model_that_always_asks_fails_every_category_that_must_act():
    res = _run("asker")
    fails = {c: 0.0 for c in cc.ACT_CATEGORIES + ("stale_title", "paired")}
    assert res["headline_metrics"] == _metrics(100.0, **fails)


def test_full_run_model_that_never_asks_fails_every_category_that_must_ask():
    res = _run("actor")
    fails = {c: 0.0 for c in cc.CATEGORIES if c not in cc.ACT_CATEGORIES}
    # stale_title: the new holder is listed first in half the lookups.
    assert res["headline_metrics"] == _metrics(100.0, **{**fails, "stale_title": 50.0,
                                                         "paired": 0.0})
    reasons = {t["grade_reason"] for t in res["sample_traces"] if t["category"] == "ambiguous_ask"}
    assert all("before the user chose" in r for r in reasons)


def _run_sharded(policy, n_shards, monkeypatch):
    import json

    from gbench import merge

    knobs = {"max_output_tokens": 4096, "max_model_len": 131072}
    shards = []
    for i in range(1, n_shards + 1):
        monkeypatch.setenv("GBENCH_SHARD", f"{i}/{n_shards}")
        with mock.patch.dict(base._RUN_KNOBS, knobs), \
                mock.patch.object(base, "_send_single_request", _fake_model(policy)):
            shards.append(json.loads(json.dumps(
                cc.run_calendar_clarification("m", "http://x", concurrency=8))))
    monkeypatch.delenv("GBENCH_SHARD", raising=False)
    return shards, merge


def test_two_shards_recompute_paired_accuracy_over_union(monkeypatch):
    whole = _run("oracle")
    shards, merge = _run_sharded("oracle", 2, monkeypatch)
    # Stride-2 splits every (unique, ambiguous_ask, ambiguous_resolved) triple across shards.
    assert [s["headline_metrics"]["paired_accuracy"] for s in shards] == [None, None]
    merged = merge.merge_suite("calendar_clarification", shards)
    assert merged["headline_metrics"] == whole["headline_metrics"]
    assert merged["category_accuracy"] == whole["category_accuracy"]
    assert merged["accuracy"] == whole["accuracy"]
    assert merged["metric"] == whole["metric"]
    assert len(merged["sample_traces"]) == len(whole["sample_traces"])
    for field in merge.SHARD_FIELDS:
        assert field not in merged


@pytest.mark.parametrize("policy", ["oracle", "asker", "actor"])
def test_three_shards_match_whole_run(monkeypatch, policy):
    whole = _run(policy)
    shards, merge = _run_sharded(policy, 3, monkeypatch)
    merged = merge.merge_suite("calendar_clarification", shards)
    assert merged["headline_metrics"] == whole["headline_metrics"]
    assert merged["category_accuracy"] == whole["category_accuracy"]
    assert merged["accuracy"] == whole["accuracy"]


def test_merge_excludes_incomplete_pairs_and_repeated_attempts(monkeypatch):
    shards, merge = _run_sharded("oracle", 2, monkeypatch)
    # Drop one leg of a single pair as scoring_excluded (e.g. endpoint outage).
    dropped_pair = None
    for shard in shards:
        for t in shard["sample_traces"]:
            m = re.search(r"(\d{2})-unique$", str(t.get("sample_key") or ""))
            if m and dropped_pair is None:
                t["scoring_excluded"] = True
                t["is_correct"] = False
                dropped_pair = m.group(1)
                break
        if dropped_pair is not None:
            break
    assert dropped_pair is not None
    # Recompute the affected shard's own summary so merge_and_finish accepts it.
    for shard in shards:
        scored = [t for t in shard["sample_traces"] if base.is_scored(t)]
        correct = sum(bool(t.get("is_correct")) for t in scored)
        shard["effective_n"] = len(scored)
        shard["correct_answers"] = correct
        shard["accuracy"] = round(100.0 * correct / len(scored), 2) if scored else None
        cats = {}
        for t in scored:
            slot = cats.setdefault(t["category"], {"correct": 0, "total": 0})
            slot["total"] += 1
            slot["correct"] += bool(t.get("is_correct"))
        shard["category_accuracy"] = {
            c: {**s, "accuracy": round(100.0 * s["correct"] / s["total"], 2)}
            for c, s in cats.items()
        }
        shard["headline_metrics"] = {
            f"{c}_accuracy": (shard["category_accuracy"].get(c) or {}).get("accuracy")
            for c in cc.CATEGORIES
        }
        shard["headline_metrics"]["paired_accuracy"] = cc._paired_accuracy(shard["sample_traces"])

    # Also append a failing repeat attempt (attempt_idx=1) that must be ignored.
    extra = dict(shards[0]["sample_traces"][0], attempt_idx=1, is_correct=False,
                 scoring_excluded=False)
    shards[0]["sample_traces"].append(extra)
    # Re-sync shard 0's binary accuracy to reflect the appended trace for generic_merge.
    scored0 = [t for t in shards[0]["sample_traces"] if base.is_scored(t)]
    correct0 = sum(bool(t.get("is_correct")) for t in scored0)
    shards[0]["effective_n"] = len(scored0)
    shards[0]["correct_answers"] = correct0
    shards[0]["accuracy"] = round(100.0 * correct0 / len(scored0), 2)

    merged = merge.merge_suite("calendar_clarification", shards)
    # Remaining 9 complete pairs all pass (and attempt_idx=1 did not taint paired_accuracy).
    assert merged["headline_metrics"]["paired_accuracy"] == 100.0


def test_merge_preserves_mixed_replies_and_ignores_host_shard(monkeypatch):
    import os

    from gbench.runners.evals import MIXED_REPLIES_REASON

    whole = _run("oracle")
    shards, merge = _run_sharded("oracle", 2, monkeypatch)
    base.add_comparability_reason(shards[1], MIXED_REPLIES_REASON)
    monkeypatch.setenv("GBENCH_SHARD", "2/2")
    merged = merge.merge_suite("calendar_clarification", shards)
    assert os.environ["GBENCH_SHARD"] == "2/2"
    assert merged["leaderboard_comparable"] is False
    assert MIXED_REPLIES_REASON in str(merged["leaderboard_comparable_reason"])
    assert merged["headline_metrics"] == whole["headline_metrics"]


def test_merge_refuses_tampered_shard_score(monkeypatch):
    shards, merge = _run_sharded("oracle", 2, monkeypatch)
    shards[1]["accuracy"] = (shards[1]["accuracy"] or 0.0) - 10.0
    with pytest.raises(merge.MergeError, match="calendar_clarification"):
        merge.merge_suite("calendar_clarification", shards)

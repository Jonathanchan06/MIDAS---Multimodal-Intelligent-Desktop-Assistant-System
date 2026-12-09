"""Reminders: the slot-to-datetime math, the post_extract guards, and the
SQLite round trip. Many cases are the failures listed in CLAUDE.md's
"Extraction design rule" — each one broke for real before it was fixed.
"""

from datetime import datetime

import pytest

from tools.reminders import (
    add_reminder,
    delete_reminders,
    describe_delete_reminders,
    get_due_reminders,
    list_reminders,
    resolve_reminder_refs,
    resolve_reminder_slots,
    resolve_when,
)

# Same pinned clock as eval/extraction_eval.py: Wednesday 2026-11-25 10:00.
NOW = datetime(2026, 11, 25, 10, 0)


def test_pinned_clock_is_a_wednesday():
    assert NOW.weekday() == 2


# --- resolve_when: extracted slots -> datetime ------------------------------

@pytest.mark.parametrize(
    "slots, expected",
    [
        ({"day": "tomorrow", "time": "08:00"}, datetime(2026, 11, 26, 8, 0)),
        # Bare time still ahead today -> today. dateparser put "at 10pm" on
        # tomorrow, one of the reasons slots replaced raw phrases.
        ({"time": "22:00"}, datetime(2026, 11, 25, 22, 0)),
        # Bare time already past today -> tomorrow.
        ({"time": "09:00"}, datetime(2026, 11, 26, 9, 0)),
        # Weekday with no time -> default 09:00.
        ({"day": "tuesday"}, datetime(2026, 12, 1, 9, 0)),
        # "next Tuesday" — both 7-8B models put it on the wrong day as ISO.
        ({"day": "next tuesday", "time": "15:00"}, datetime(2026, 12, 1, 15, 0)),
        # Today's own weekday: today if the time is still ahead...
        ({"day": "wednesday", "time": "15:00"}, datetime(2026, 11, 25, 15, 0)),
        # ...otherwise a week out.
        ({"day": "wednesday", "time": "08:00"}, datetime(2026, 12, 2, 8, 0)),
        ({"day": "tonight"}, datetime(2026, 11, 25, 21, 0)),
        ({"in_minutes": 30}, datetime(2026, 11, 25, 10, 30)),
        ({"day": "date", "date": "12-03"}, datetime(2026, 12, 3, 9, 0)),
        # A date with no day means the date; already past -> next year.
        ({"date": "01-05"}, datetime(2027, 1, 5, 9, 0)),
        # The day slot wins over the model's own calendar math in `date`.
        ({"day": "tomorrow", "time": "08:00", "date": "12-25"}, datetime(2026, 11, 26, 8, 0)),
        # Tolerated time spellings (the schema asks for HH:MM).
        ({"day": "today", "time": "3pm"}, datetime(2026, 11, 25, 15, 0)),
        ({"day": "today", "time": "noon"}, datetime(2026, 11, 25, 12, 0)),
    ],
)
def test_resolve_when(slots, expected):
    assert resolve_when(**slots, now=NOW) == expected


@pytest.mark.parametrize(
    "slots, message",
    [
        ({}, "didn't catch when"),
        ({"day": "today", "time": "25:00"}, "could not understand the time"),
        ({"day": "today", "time": "08:00"}, "already passed"),
        ({"day": "date"}, "didn't catch which date"),
    ],
)
def test_resolve_when_refuses_instead_of_guessing(slots, message):
    with pytest.raises(ValueError, match=message):
        resolve_when(**slots, now=NOW)


# --- resolve_reminder_slots: drop an in_minutes the user never said ---------

def test_in_minutes_dropped_when_user_gave_a_day_and_time():
    # Observed: qwen3 returned in_minutes=1440 alongside correct day/time,
    # and in_minutes wins in resolve_when.
    args = {"text": "x", "day": "tomorrow", "time": "08:00", "in_minutes": 1440}
    assert resolve_reminder_slots("remind me tomorrow at 8am to x", args)["in_minutes"] == 0


@pytest.mark.parametrize(
    "text, minutes",
    [
        ("remind me in 30 minutes to stretch", 30),
        ("remind me in an hour to call", 60),
        ("remind me in half an hour", 30),
    ],
)
def test_in_minutes_kept_for_relative_times(text, minutes):
    args = {"text": "x", "day": "", "time": "", "in_minutes": minutes}
    assert resolve_reminder_slots(text, args)["in_minutes"] == minutes


# --- SQLite round trip (temp database from conftest) ------------------------

def test_add_list_and_due():
    add_reminder("call mom", "2026-12-01T17:00:00")
    add_reminder("pay rent", "2026-11-20T09:00:00")

    upcoming = list_reminders()
    assert [r["text"] for r in upcoming] == ["pay rent", "call mom"]  # ordered by time

    due = get_due_reminders(now="2026-11-25T10:00:00")
    assert [r["text"] for r in due] == ["pay rent"]
    # Marked done: never fires twice, and drops off the default list.
    assert get_due_reminders(now="2026-11-25T10:00:00") == []
    assert [r["text"] for r in list_reminders()] == ["call mom"]
    assert len(list_reminders(include_done=True)) == 2


def test_add_reminder_rejects_unparseable_time():
    with pytest.raises(ValueError, match="could not understand"):
        add_reminder("x", "blorp")
    assert list_reminders(include_done=True) == []


# --- delete by description (resolve_reminder_refs) --------------------------

@pytest.fixture
def seeded():
    rows = {}
    for text in ["call mom", "call dad", "dentist appointment", "take medication"]:
        rows[text] = add_reminder(text, "2026-12-01T17:00:00")["id"]
    return rows


def _resolve(text, refs):
    return resolve_reminder_refs(text, {"reminders": refs})


def test_delete_by_name(seeded):
    result = _resolve("cancel my reminder to call mom", ["call mom"])
    assert result == {"reminder_ids": [seeded["call mom"]], "unresolved": []}


def test_ambiguous_reference_resolves_to_nothing(seeded):
    result = _resolve("cancel my call reminder", ["call"])
    assert result["reminder_ids"] == []
    assert "which one?" in result["unresolved"][0]["reason"]


def test_unknown_reference(seeded):
    result = _resolve("cancel the vet reminder", ["vet"])
    assert result["reminder_ids"] == []
    assert "no upcoming reminder matches" in result["unresolved"][0]["reason"]


def test_word_inside_a_longer_word(seeded):
    assert _resolve("cancel my meds reminder", ["meds"])["reminder_ids"] == [seeded["take medication"]]


def test_clock_time_in_reference_is_ignored(seeded):
    result = _resolve("cancel my 6am dentist reminder", ["my 6am dentist reminder"])
    assert result["reminder_ids"] == [seeded["dentist appointment"]]


def test_number_counts_only_if_the_user_said_it(seeded):
    dentist = seeded["dentist appointment"]
    said = _resolve(f"delete reminder #{dentist}", [str(dentist)])
    assert said["reminder_ids"] == [dentist]
    # Observed: reminder_id 0 for "cancel my reminder to call mom".
    invented = _resolve("cancel my reminder to call mom", ["0"])
    assert invented["reminder_ids"] == []
    # Inside a longer number doesn't count: "11am" didn't say "#1".
    mom = seeded["call mom"]
    inside = _resolve(f"cancel my {mom}{mom}am reminder", [str(mom)])
    assert inside["reminder_ids"] == []


def test_delete_all_is_refused(seeded):
    result = _resolve("delete all my reminders", ["all"])
    assert result["reminder_ids"] == []
    assert "not all of them" in result["unresolved"][0]["reason"]


def test_blank_extra_entry_is_dropped(seeded):
    result = _resolve("cancel the dentist", ["", "dentist"])
    assert result == {"reminder_ids": [seeded["dentist appointment"]], "unresolved": []}


def test_nothing_extracted():
    result = _resolve("cancel it", [])
    assert result["reminder_ids"] == []
    assert result["unresolved"]


def test_delete_end_to_end_only_touches_resolved_rows(seeded):
    resolved = _resolve("cancel dentist and the call one", ["dentist", "call"])
    result = delete_reminders(**resolved)

    assert [r["text"] for r in result["deleted"]] == ["dentist appointment"]
    remaining = {r["text"] for r in list_reminders()}
    assert remaining == {"call mom", "call dad", "take medication"}
    message = describe_delete_reminders(result)
    assert 'Deleted reminder: "dentist appointment".' in message
    assert "which one?" in message

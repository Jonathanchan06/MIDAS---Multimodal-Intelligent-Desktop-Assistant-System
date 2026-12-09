"""Wardrobe post_extract guards: they check the extraction model's output
against the user's own words before anything touches the database. Most
cases are incidents from CLAUDE.md / CHANGELOG — keep them passing.
"""

import numpy as np
import pytest

import config
from tools import wardrobe
from tools.wardrobe import (
    _category_from_name,
    _has_evidence,
    _match_item,
    _mentions,
    _record_suggestion,
    add_wardrobe_items,
    delete_wardrobe_items,
    list_wardrobe_items,
    resolve_add_items,
    resolve_delete_refs,
    resolve_fit_occasion,
    resolve_list_category,
    resolve_update_refs,
    resolve_worn_refs,
)

ROWS = [
    {"id": 1, "name": "peacoat", "color": "navy", "category": "outerwear"},
    {"id": 2, "name": "grey hoodie", "color": "grey", "category": "top"},
    {"id": 3, "name": "black hoodie", "color": "black", "category": "top"},
    {"id": 4, "name": "black henley top", "color": "black", "category": "top"},
    {"id": 5, "name": "thermal shirt", "color": "white", "category": "top"},
]


@pytest.fixture
def wardrobe_rows(monkeypatch):
    """resolve_* read the table via list_wardrobe_items; serve fixed rows."""
    monkeypatch.setattr(wardrobe, "list_wardrobe_items", lambda category=None: list(ROWS))
    return ROWS


# --- _mentions: keywords match at the start of a word -----------------------

@pytest.mark.parametrize(
    "text, keywords, expected",
    [
        ("what's in my closet", ["hat"], False),  # 'hat' inside "what's"
        ("going to brunch", ["run"], False),       # 'run' inside "brunch"
        ("I need a hat", ["hat"], True),
        ("make it warmer", ["warm"], True),        # prefixes are intended
    ],
)
def test_mentions(text, keywords, expected):
    assert _mentions(text, keywords) is expected


# --- adds: drop items the user didn't name ----------------------------------

def test_add_compares_word_by_word():
    # A double space once made this exact-substring check reject the item.
    args = {"items": [{"name": "black henley top", "category": "outerwear"}]}
    kept = resolve_add_items("add a black  henley top", args)["items"]
    assert [i["name"] for i in kept] == ["black henley top"]
    assert kept[0]["category"] == "top"  # corrected from the name


def test_misrouted_add_adds_nothing():
    # Incident: "list wardrobe now" was routed here and extraction copied
    # ~19 items out of history, duplicating 18 of them.
    args = {"items": [{"name": r["name"], "category": r["category"]} for r in ROWS]}
    assert resolve_add_items("list wardrobe now", args) == {"items": []}


@pytest.mark.parametrize(
    "name, category",
    [
        ("navy crewneck sweater", "top"),  # was saved as outerwear
        ("boot cut jeans", None),          # names both shoes and bottoms
        ("mystery garment", None),
    ],
)
def test_category_from_name(name, category):
    assert _category_from_name(name) == category


# --- list / suggest_fit: ground free-text fields in the user's words --------

@pytest.mark.parametrize(
    "text, extracted, expected",
    [
        ("what's in my closet", "accessory", "all"),
        ("what's in my wardrobe", "outerwear", "all"),
        ("show me my hats", "accessory", "accessory"),
        ("list everything", "all", "all"),
    ],
)
def test_list_category(text, extracted, expected):
    assert resolve_list_category(text, {"category": extracted}) == {"category": expected}


@pytest.mark.parametrize(
    "text, extracted, expected",
    [
        # qwen3 padded a plain request with invented context.
        ("what should I wear today", "daily wear/office work", ""),
        ("what should I wear to a wedding", "wedding reception", "wedding"),
    ],
)
def test_fit_occasion(text, extracted, expected):
    assert resolve_fit_occasion(text, {"occasion": extracted}) == {"occasion": expected}


# --- _match_item: one reference -> exactly one row --------------------------

def test_match_part_of_a_word():
    assert _match_item("coat", ROWS, "remove my coat")[0]["id"] == 1


def test_match_ambiguous_refuses():
    row, reason = _match_item("hoodie", ROWS, "delete my hoodie")
    assert row is None and "which one?" in reason


def test_match_exact_name_breaks_a_tie():
    rows = [*ROWS, {"id": 6, "name": "hoodie", "color": None, "category": "top"}]
    assert _match_item("hoodie", rows, "delete my hoodie")[0]["id"] == 6


def test_match_by_color_and_name():
    assert _match_item("grey hoodie", ROWS, "delete my grey hoodie")[0]["id"] == 2


def test_number_counts_only_if_the_user_said_it():
    assert _match_item("1", ROWS, "delete item 1")[0]["id"] == 1
    # Observed: item_id 1 for "set my peacoat's warmth to 5".
    row, reason = _match_item("1", ROWS, "set my peacoat's warmth to 5")
    assert row is None
    row, reason = _match_item("9", ROWS, "delete item 9")
    assert row is None and "no item #9" in reason


def test_match_nothing():
    row, reason = _match_item("", ROWS, "delete it")
    assert row is None and "didn't catch" in reason


# --- updates: keep only changes the user asked for --------------------------

@pytest.mark.parametrize(
    "field, value, text, expected",
    [
        ("category", "outerwear", "mark my thermal shirt as a base layer", False),
        ("layer", "base", "mark my thermal shirt as a base layer", True),
        ("warmth_level", 5, "my peacoat is warmer than i said", True),
        ("warmth_level", 5, "rename my peacoat", False),
        ("color", "blue", "anything", True),  # free-text fields: other checks
    ],
)
def test_has_evidence(field, value, text, expected):
    assert _has_evidence(field, value, text) is expected


def test_update_drops_a_field_nobody_asked_for(wardrobe_rows):
    text = "mark my thermal shirt as a base layer"
    args = {"updates": [{"item": "thermal shirt", "layer": "base", "category": "outerwear"}]}
    assert resolve_update_refs(text, args) == {
        "updates": [{"item_id": 5, "layer": "base"}],
        "unresolved": [],
    }


def test_update_drops_a_value_copied_from_the_reference(wardrobe_rows):
    # Observed with qwen2.5:7b: color came back as the item's current color.
    text = "change my grey hoodie to blue"
    copied = resolve_update_refs(text, {"updates": [{"item": "grey hoodie", "color": "grey"}]})
    assert copied["updates"] == []
    assert "couldn't tell what to change" in copied["unresolved"][0]["reason"]

    asked = resolve_update_refs(text, {"updates": [{"item": "grey hoodie", "color": "blue"}]})
    assert asked["updates"] == [{"item_id": 2, "color": "blue"}]


def test_ambiguous_delete_deletes_nothing(wardrobe_rows):
    result = resolve_delete_refs("delete my hoodie", {"items": ["hoodie"]})
    assert result["item_ids"] == []
    assert "which one?" in result["unresolved"][0]["reason"]


# --- mark_worn: "that" means the last suggestion ----------------------------

def test_worn_that_without_a_recent_suggestion():
    result = resolve_worn_refs("i wore that", {"items": ["that"]})
    assert result["item_ids"] == []
    assert "haven't suggested" in result["unresolved"][0]["reason"]


def test_worn_that_uses_the_last_suggestion():
    _record_suggestion([1, 4])
    assert resolve_worn_refs("wearing it", {"items": []}) == {"item_ids": [1, 4], "unresolved": []}


# --- add + delete against the temp database, embedding mocked ---------------

def test_add_and_delete_round_trip(monkeypatch):
    calls = []

    def fake_embed(text):
        calls.append(text)
        return np.ones(8, dtype=config.EMBED_DTYPE)

    monkeypatch.setattr(wardrobe.memory, "embed_text", fake_embed)

    result = add_wardrobe_items([
        {"category": "top", "name": "black henley top", "color": "black"},
        {"category": "not-a-category", "name": "mystery"},
    ])
    assert [i["name"] for i in result["added"]] == ["black henley top"]
    assert result["failed"][0]["name"] == "mystery"  # one bad item doesn't sink the batch
    assert len(calls) == 1

    resolved = resolve_delete_refs("remove my henley", {"items": ["henley"]})
    delete_wardrobe_items(**resolved)
    assert list_wardrobe_items() == []

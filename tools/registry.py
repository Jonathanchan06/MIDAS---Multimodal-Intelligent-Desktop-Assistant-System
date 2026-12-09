"""TOOL_REGISTRY: every tool wired into one flat dict for the orchestrator.

Every capability lives as an isolated, deterministic function under
tools/. This module's only job is to wire those functions (plus their
Ollama-schema-shaped metadata) into one flat TOOL_REGISTRY dict — no
if/else dispatch chains anywhere. It lives here rather than in main.py so
anything that needs the registry (the eval harness, tests) can import it
without pulling in the desktop UI or the audio stack.

Each entry's "route" is the arch-router label Python matches on to invoke
that tool deterministically (see core/orchestrator.py) — the model never
chooses whether to call a tool. "describe" is a plain-Python formatter
for the tool's result; "speak_prose" opts into an LLM prose pass instead,
naming which prompt/style to format with (see Orchestrator._prose_formatters)
for a tool whose result is meant to be read aloud rather than shown as text.
"spoken" (optional) is a shorter formatter used for speech only, when the
on-screen text (e.g. a full list) would be slow and useless read aloud.
"""

from tools.briefing import BRIEFING_SCHEMA, run_morning_briefing
from tools.reminders import (
    ADD_REMINDER_SCHEMA,
    DELETE_REMINDER_SCHEMA,
    LIST_REMINDERS_SCHEMA,
    add_reminder_from_slots,
    delete_reminders,
    describe_add_reminder,
    describe_delete_reminders,
    describe_list_reminders,
    list_reminders,
    resolve_reminder_refs,
    resolve_reminder_slots,
    speak_list_reminders,
)
from tools.wardrobe import (
    ADD_WARDROBE_ITEM_SCHEMA,
    DELETE_WARDROBE_ITEM_SCHEMA,
    LIST_WARDROBE_ITEMS_SCHEMA,
    MARK_WORN_SCHEMA,
    SUGGEST_FIT_SCHEMA,
    UPDATE_WARDROBE_ITEM_SCHEMA,
    add_wardrobe_items,
    delete_wardrobe_items,
    describe_add_wardrobe_items,
    describe_delete_wardrobe_items,
    describe_list_wardrobe_items,
    describe_mark_worn,
    describe_update_wardrobe_items,
    list_wardrobe_items,
    mark_worn,
    resolve_add_items,
    resolve_delete_refs,
    resolve_fit_occasion,
    resolve_list_category,
    resolve_update_refs,
    resolve_worn_refs,
    speak_list_wardrobe_items,
    suggest_fit,
    update_wardrobe_items,
)

TOOL_REGISTRY = {
    "run_morning_briefing": {
        "fn": run_morning_briefing,
        "schema": BRIEFING_SCHEMA,
        "route": "briefing",
        "speak_prose": "briefing",
    },
    "add_reminder": {
        "fn": add_reminder_from_slots,
        "schema": ADD_REMINDER_SCHEMA,
        "route": "add_reminder",
        "describe": describe_add_reminder,
        "post_extract": resolve_reminder_slots,
    },
    "list_reminders": {
        "fn": list_reminders,
        "schema": LIST_REMINDERS_SCHEMA,
        "route": "list_reminders",
        "describe": describe_list_reminders,
        "spoken": speak_list_reminders,
    },
    "delete_reminder": {
        "fn": delete_reminders,
        "schema": DELETE_REMINDER_SCHEMA,
        "route": "delete_reminder",
        "describe": describe_delete_reminders,
        "post_extract": resolve_reminder_refs,
    },
    "suggest_fit": {
        "fn": suggest_fit,
        "schema": SUGGEST_FIT_SCHEMA,
        "route": "suggest_fit",
        "speak_prose": "outfit",
        "post_extract": resolve_fit_occasion,
    },
    "add_wardrobe_item": {
        "fn": add_wardrobe_items,
        "schema": ADD_WARDROBE_ITEM_SCHEMA,
        "route": "add_wardrobe_item",
        "describe": describe_add_wardrobe_items,
        "post_extract": resolve_add_items,
    },
    "list_wardrobe_items": {
        "fn": list_wardrobe_items,
        "schema": LIST_WARDROBE_ITEMS_SCHEMA,
        "route": "list_wardrobe_items",
        "describe": describe_list_wardrobe_items,
        "spoken": speak_list_wardrobe_items,
        "post_extract": resolve_list_category,
    },
    "delete_wardrobe_item": {
        "fn": delete_wardrobe_items,
        "schema": DELETE_WARDROBE_ITEM_SCHEMA,
        "route": "delete_wardrobe_item",
        "describe": describe_delete_wardrobe_items,
        "post_extract": resolve_delete_refs,
    },
    "update_wardrobe_item": {
        "fn": update_wardrobe_items,
        "schema": UPDATE_WARDROBE_ITEM_SCHEMA,
        "route": "update_wardrobe_item",
        "describe": describe_update_wardrobe_items,
        "post_extract": resolve_update_refs,
    },
    "mark_worn": {
        "fn": mark_worn,
        "schema": MARK_WORN_SCHEMA,
        "route": "mark_worn",
        "describe": describe_mark_worn,
        "post_extract": resolve_worn_refs,
    },
}

# SPDX-License-Identifier: Apache-2.0
"""Bilingual inference questions matching the TELL V16/V6.1 training protocol.

Uses the TELL V16/V6.1 compact context and two-query protocol.
"""

from __future__ import annotations

import math
from typing import Any


PROMPT_VERSION = "v16_consistent_old_or_pipeline_v61_two_query_all_action_bbox_v2_bilingual"
OUTPUT_LANGUAGE = "Chinese"
OUTPUT_SCHEMA = "v61_two_query_screen2_action3_all_bbox"
POINT_KINDS = {"click", "tap", "long_press", "double_click"}
SWIPE_KINDS = {"swipe", "scroll"}


def answer_instruction(language: str) -> str:
    if language not in {"Chinese", "English"}:
        raise ValueError("Output language must be Chinese or English")
    return f"Answer in {language}."


def screen_question(language: str = OUTPUT_LANGUAGE) -> str:
    return (
        "Describe the current screenshot and return:\n"
        "current_page: the current app, page, dialog, or panel.\n"
        "action_relevant_screen_info: visible information relevant to the action, without naming its target or purpose.\n"
        "Use context only to disambiguate the screenshot.\n"
        f"{answer_instruction(language)}"
    )


def _coordinates(*values: Any) -> None:
    if not all(
        isinstance(value, (int, float)) and not isinstance(value, bool)
        and math.isfinite(value) and 0 <= value <= 1000
        for value in values
    ):
        raise ValueError("action coordinates must be finite numbers in 0-1000")


def point_question(kind: str, value: dict[str, Any], language: str = OUTPUT_LANGUAGE) -> str:
    x, y = value.get("x"), value.get("y")
    _coordinates(x, y)
    display = {"long_press": "long-press", "double_click": "double-click"}.get(kind, kind)
    return (
        f"Given the {display} action at normalized x={x:g}, y={y:g} in the 0-1000 top-left coordinate system, return:\n"
        "action_ui_bbox: the bbox of the complete clickable element or container containing the point.\n"
        "action_ui_target: its short visible name.\n"
        "action_purpose: its concise function or semantic meaning.\n"
        "For a row, menu item, card, tab, or navigation item, include the whole container. Use context only to disambiguate the target.\n"
        "For stateful controls, action_purpose must explicitly state the resulting state (for example, on or off, selected or unselected, checked or unchecked).\n"
        f"{answer_instruction(language)}"
    )


def type_question(language: str = OUTPUT_LANGUAGE) -> str:
    return (
        "Given the TYPE action, return:\n"
        "action_ui_bbox: the bbox of the editable field receiving the text.\n"
        "action_ui_target: its short visible name.\n"
        "action_purpose: briefly describe entering the new text shown in that field.\n"
        "Use the previous action to locate the focused field, then verify the field and read its new text from the current screenshot. Do not copy text from context.\n"
        f"{answer_instruction(language)}"
    )


def swipe_question(value: dict[str, Any], language: str = OUTPUT_LANGUAGE) -> str:
    start, end = value.get("start"), value.get("end")
    if not isinstance(start, dict) or not isinstance(end, dict):
        raise ValueError("swipe action lacks normalized start/end")
    sx, sy, ex, ey = start.get("x"), start.get("y"), end.get("x"), end.get("y")
    _coordinates(sx, sy, ex, ey)
    direction = str(value.get("direction") or "").lower()
    words = {"up": "upward", "down": "downward", "left": "leftward", "right": "rightward"}
    if direction not in words:
        raise ValueError(f"unsupported swipe direction: {direction!r}")
    return (
        f"Given a finger swipe {words[direction]} from normalized ({sx:g}, {sy:g}) to ({ex:g}, {ey:g}) in the 0-1000 top-left coordinate system, return:\n"
        "action_ui_bbox: the bbox of the complete visible area or control affected by the gesture.\n"
        "action_ui_target: the visible area or control affected by the gesture.\n"
        "action_purpose: the finger movement and its visible function.\n"
        "Direction refers to finger movement. Use context only to disambiguate the affected area or control.\n"
        f"{answer_instruction(language)}"
    )


def action_question(kind: str, value: dict[str, Any], language: str = OUTPUT_LANGUAGE) -> str:
    kind = kind.strip().lower().replace("-", "_")
    if kind in POINT_KINDS:
        return point_question(kind, value, language)
    if kind in SWIPE_KINDS:
        return swipe_question(value, language)
    if kind == "type":
        return type_question(language)
    # Unknown actions must not silently turn into click training examples.
    raise ValueError(f"action kind outside TELL training protocol: {kind!r}")


def build_queries(action: str | None = None, question: str | None = None, language: str = OUTPUT_LANGUAGE) -> list[dict[str, str]]:
    queries = [{"id": "s1", "type": "screen_description", "question": question or screen_question(language)}]
    if action is not None:
        queries.append({"id": "a1", "type": "action_description", "question": action})
    return queries

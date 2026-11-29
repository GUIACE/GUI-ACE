from __future__ import annotations
import re
from typing import Any
NORMALIZATION_VERSION = 'physical_swipe_direction'
SWIPE_KINDS = {'scroll', 'swipe'}
EN_DIRECTIONS = {'upward', 'downward', 'leftward', 'rightward'}
ZH_DIRECTIONS = {'upward': '上', 'downward': '下', 'leftward': '左', 'rightward': '右'}

def _coordinate(point: Any, axis: str) -> float:
    if not isinstance(point, dict):
        raise ValueError('SWIPE start/end must be objects')
    try:
        value = float(point[axis])
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'invalid SWIPE {axis} coordinate') from exc
    if not 0 <= value <= 1000:
        raise ValueError(f'SWIPE {axis} coordinate is outside 0-1000')
    return value

def physical_direction(action: dict[str, Any]) -> str:
    start = action.get('start')
    end = action.get('end')
    sx, sy = (_coordinate(start, 'x'), _coordinate(start, 'y'))
    ex, ey = (_coordinate(end, 'x'), _coordinate(end, 'y'))
    dx, dy = (ex - sx, ey - sy)
    if dx == 0 and dy == 0:
        raise ValueError('SWIPE start and end points are identical')
    if abs(dx) > 1.4 * abs(dy):
        return 'rightward' if dx > 0 else 'leftward'
    return 'downward' if dy > 0 else 'upward'

def normalize_swipe_action(action: dict[str, Any]) -> dict[str, Any]:
    result = dict(action)
    kind = str(result.get('kind') or '').lower().replace('-', '_')
    if kind not in SWIPE_KINDS:
        return result
    result['kind'] = 'scroll'
    result['direction'] = physical_direction(result)
    return result

def _strip_terminal_punctuation(text: str) -> tuple[str, str]:
    cleaned = str(text or '').strip()
    if cleaned.endswith(('.', '!', '?')):
        return (cleaned[:-1].rstrip(), cleaned[-1])
    if cleaned.endswith(('。', '！', '？')):
        return (cleaned[:-1].rstrip(), cleaned[-1])
    return (cleaned, '')

def _lower_action_verb(text: str) -> str:
    match = re.match('(Reveal|View|Browse|Select|Adjust|Change|Show|Open|Navigate|Move|Display|Explore|Choose)\\b', text)
    if not match:
        return text
    return match.group(1).lower() + text[match.end():]

def _english_effect(purpose: str) -> tuple[str, str]:
    text, punctuation = _strip_terminal_punctuation(purpose)
    if not text:
        return ('perform the described swipe action', punctuation)
    body = re.sub('^To\\s+', '', text, count=1, flags=re.I).strip()
    action_led = bool(re.match('^(?:swipe|scroll|drag|move)\\b', body, flags=re.I))
    if action_led:
        connector = re.search('\\bto\\s+(?=(?:reveal|view|browse|select|adjust|change|show|open|navigate|move|display|explore|choose)\\b)', body, flags=re.I)
        if connector:
            return (_lower_action_verb(body[connector.end():].strip()), punctuation)
        conjunction = re.search('\\band\\s+(?=(?:reveal|view|browse|select|adjust|change|show|open|navigate|move|display|explore|choose)\\b)', body, flags=re.I)
        if conjunction:
            return (_lower_action_verb(body[conjunction.end():].strip()), punctuation)
        gerund = re.search(',\\s*(revealing|viewing|browsing|selecting|adjusting|changing|showing|opening|displaying)\\s+', body, flags=re.I)
        if gerund:
            base = {'revealing': 'reveal', 'viewing': 'view', 'browsing': 'browse', 'selecting': 'select', 'adjusting': 'adjust', 'changing': 'change', 'showing': 'show', 'opening': 'open', 'displaying': 'display'}[gerund.group(1).lower()]
            return (base + ' ' + body[gerund.end():].strip(), punctuation)
        body = re.sub('^(?:swipe|scroll|drag|move)\\s+(?:up|upward|down|downward|left|leftward|right|rightward)\\b\\s*', '', body, count=1, flags=re.I).strip()
        if not body:
            body = 'perform the described swipe action'
        elif re.match('^(?:the|a|an)\\b', body, flags=re.I):
            body = 'interact with ' + body
        return (_lower_action_verb(body), punctuation)
    return (_lower_action_verb(body), punctuation)

def _chinese_effect(purpose: str) -> tuple[str, str]:
    text, punctuation = _strip_terminal_punctuation(purpose)
    if not text:
        return ('执行该滑动操作', punctuation)
    marker = re.search('(?:以便|从而|以|来)(.+)$', text)
    if marker and marker.group(1).strip():
        return (marker.group(1).strip(' ，,'), punctuation)
    action_match = re.match('^向[上下左右](?:滑动|滚动|拖动)(?:手指)?', text)
    if action_match:
        remainder = text[action_match.end():].strip(' ，,')
        semantic = re.search('(查看|浏览|调整|选择|显示|切换|改变|进入|翻到|定位|移动).+$', remainder)
        if semantic:
            return (semantic.group(0), punctuation)
        if remainder:
            return (remainder, punctuation)
        return ('执行该滑动操作', punctuation)
    return (text, punctuation)

def normalize_swipe_purpose(purpose: str, action: dict[str, Any], language: str) -> tuple[str, dict[str, Any]]:
    normalized_action = normalize_swipe_action(action)
    direction = normalized_action['direction']
    original = str(purpose or '').strip()
    metadata_direction = str(action.get('direction') or '').lower()
    if language == 'zh':
        canonical_prefix = f'向{ZH_DIRECTIONS[direction]}滑动'
        if original.startswith(canonical_prefix) and '手指' not in original:
            normalized = original
        else:
            effect, punctuation = _chinese_effect(original)
            normalized = f"{canonical_prefix}，以{effect}{punctuation or '。'}"
    else:
        canonical_prefix = f'Swipe {direction}'
        if re.match(f'^{re.escape(canonical_prefix)}\\b', original) and (not re.search('\\b(?:the\\s+)?finger\\b', original, flags=re.I)):
            normalized = original
        else:
            effect, punctuation = _english_effect(original)
            normalized = f"{canonical_prefix} to {effect}{punctuation or '.'}"
    audit = {'version': NORMALIZATION_VERSION, 'computed_direction': direction, 'metadata_direction_before_normalization': metadata_direction or None, 'metadata_direction_matched': metadata_direction == direction, 'original_action_purpose': original, 'normalized_action_purpose': normalized, 'changed': original != normalized, 'model_retry_used': False}
    return (normalized, audit)

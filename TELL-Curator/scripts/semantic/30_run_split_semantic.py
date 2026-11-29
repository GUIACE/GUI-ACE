from __future__ import annotations
import argparse
import base64
import concurrent.futures
import hashlib
import json
import os
import random
import re
import threading
import time
from collections import Counter
from io import BytesIO
from pathlib import Path
from typing import Any
import requests
from PIL import Image, ImageDraw, ImageFile
from swipe_direction import NORMALIZATION_VERSION, normalize_swipe_action, normalize_swipe_purpose
ImageFile.LOAD_TRUNCATED_IMAGES = True
DEFAULT_MODEL = os.environ['ANNOTATION_MODEL']
ENDPOINT = os.getenv('TEACHER_API_BASE_URL', '').rstrip('/') + '/chat/completions'
OUTPUT_LANGUAGE_VALIDATION_VERSION = 'screen_info_and_purpose'
PIPELINE_VERSION = 'TELL-Curator'
STRICT_MARKER_RE = re.compile('action[ _-]?scope|当前动作区域|当前操作区域|操作区域|(?:highlighted|marked|outlined) (?:by|with|in) (?:a |the )?blue (?:bounding )?(?:box|boundary|border|rectangle)|被蓝色?(?:框|边界|矩形)(?:标出|框选|高亮)|蓝框(?:标出|框选|高亮)|(?:artificial|synthetic) (?:blue|red)|人工(?:蓝框|红点|轨迹)', re.I)

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]

def valid_bbox(value: Any) -> list[int] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        bbox = [int(round(float(item))) for item in value]
    except (TypeError, ValueError, OverflowError):
        return None
    if not (0 <= bbox[0] < bbox[2] <= 1000 and 0 <= bbox[1] < bbox[3] <= 1000):
        return None
    return bbox

def bbox_index(path: Path | None) -> dict[str, list[int]]:
    if path is None:
        return {}
    result: dict[str, list[int]] = {}
    for row in read_jsonl(path):
        identifier = str(row.get('id') or row.get('sample_id') or '')
        bbox = valid_bbox(row.get('candidate_bbox_1000') or row.get('predicted_bbox_1000') or row.get('action_bbox_1000') or row.get('anchor_bbox_1000'))
        if not identifier or bbox is None:
            continue
        if identifier in result and result[identifier] != bbox:
            raise ValueError(f'conflicting bbox for {identifier}')
        result[identifier] = bbox
    return result

def image_data_url(path: Path, max_side: int, quality: int) -> str:
    image = Image.open(path).convert('RGB')
    scale = min(1.0, max_side / max(image.size)) if max_side > 0 else 1.0
    if scale < 1.0:
        image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.Resampling.LANCZOS)
    output = BytesIO()
    image.save(output, format='JPEG', quality=quality, optimize=True)
    return 'data:image/jpeg;base64,' + base64.b64encode(output.getvalue()).decode('ascii')

def prompt_version(visual_cue, action_kind=None):
    return 'TELL-Curator-' + str(action_kind or 'point') + '-' + visual_cue

def routed_visual_cue(row: dict[str, Any], default_visual_cue: str, type_visual_cue: str | None) -> str:
    action_kind = str(action_of(row).get('kind') or '').lower()
    if action_kind == 'type' and type_visual_cue:
        return type_visual_cue
    return default_visual_cue

def visual_cue_data_url(path: Path, bbox: list[int] | None, max_side: int, visual_cue: str) -> str:
    image = Image.open(path).convert('RGB')
    scale = min(1.0, max_side / max(image.size)) if max_side > 0 else 1.0
    if scale < 1.0:
        image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(image, 'RGBA')
    width, height = image.size
    if bbox is None:
        raise ValueError(f'visual cue {visual_cue} requires a bbox')
    x1, y1, x2, y2 = bbox
    pixel_box = (round(x1 / 1000 * (width - 1)), round(y1 / 1000 * (height - 1)), round(x2 / 1000 * (width - 1)), round(y2 / 1000 * (height - 1)))
    box_width = max(3, round(min(width, height) / 180))
    draw.rectangle(pixel_box, outline=(20, 105, 255, 245), width=box_width)
    output = BytesIO()
    image.save(output, format='PNG', optimize=True)
    return 'data:image/png;base64,' + base64.b64encode(output.getvalue()).decode('ascii')

def stage2_bbox_crop_data_url(path: Path, bbox: list[int], max_side: int, action: dict[str, Any] | None=None) -> tuple[str, list[int]]:
    box_width = bbox[2] - bbox[0]
    box_height = bbox[3] - bbox[1]
    pad_x = max(18, min(70, round(box_width * 0.1)))
    pad_y = max(18, min(70, round(box_height * 0.25)))
    crop_box = [max(0, bbox[0] - pad_x), max(0, bbox[1] - pad_y), min(1000, bbox[2] + pad_x), min(1000, bbox[3] + pad_y)]
    image = Image.open(path).convert('RGB')
    pixels = (round(crop_box[0] / 1000 * image.width), round(crop_box[1] / 1000 * image.height), round(crop_box[2] / 1000 * image.width), round(crop_box[3] / 1000 * image.height))
    crop = image.crop(pixels)
    scale = min(3.0, max_side / max(crop.size)) if max_side > 0 else 1.0
    if scale != 1.0:
        crop = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(crop, 'RGBA')
    width, height = crop.size
    crop_width = crop_box[2] - crop_box[0]
    crop_height = crop_box[3] - crop_box[1]

    def local_x(value: float) -> float:
        return (value - crop_box[0]) / crop_width * (width - 1)

    def local_y(value: float) -> float:
        return (value - crop_box[1]) / crop_height * (height - 1)
    draw.rectangle((local_x(bbox[0]), local_y(bbox[1]), local_x(bbox[2]), local_y(bbox[3])), outline=(20, 105, 255, 245), width=max(3, round(min(width, height) / 180)))
    action = action or {}
    output = BytesIO()
    crop.save(output, format='PNG', optimize=True)
    return ('data:image/png;base64,' + base64.b64encode(output.getvalue()).decode('ascii'), crop_box)

def language_of(row: dict[str, Any]) -> str:
    language = str((row.get('metadata') or {}).get('language') or '').lower()
    return 'zh' if language.startswith('zh') or language in {'cn', 'chinese'} else 'en'

def action_of(row: dict[str, Any]) -> dict[str, Any]:
    action = dict((row.get('metadata') or {}).get('converted_action') or {})
    kind = str(action.get('kind') or '').lower()
    if kind in {'scroll', 'swipe'}:
        action = normalize_swipe_action(action)
    return action

def select_images(row: dict[str, Any], action: dict[str, Any]) -> tuple[Path, Path | None, str]:
    before = Path(str(row.get('image') or ''))
    after = Path(str(row.get('image_after') or '')) if row.get('image_after') else None
    if action.get('kind') == 'type':
        metadata = row.get('metadata') or {}
        explicit = metadata.get('original_image_after_type')
        if metadata.get('type_image_mode') == 'post_type_image_as_primary':
            primary = before
        else:
            if not explicit and after is None:
                raise ValueError('TYPE requires a post-input screenshot')
            primary = Path(str(explicit)) if explicit else after
        return (primary, None, 'type_after_single')
    if after is not None and after.is_file() and (after.resolve() != before.resolve()):
        return (before, after, 'before_after')
    return (before, None, 'before_single')

def type_purpose(language: str, typed_text: str) -> str:
    prefix = '输入' if language == 'zh' else 'Enter'
    return f'{prefix} "{typed_text}"'

def payload_used_as_target_name(target: str, typed_text: str) -> bool:
    target = str(target or '').strip()
    typed_text = str(typed_text or '')
    if not target or not typed_text:
        return False
    if target == typed_text:
        return True
    quoted = {f'"{typed_text}"', f"'{typed_text}'", f'“{typed_text}”', f'‘{typed_text}’'}
    if any((value in target for value in quoted)):
        return True
    return len(typed_text) >= 4 and typed_text in target

def _four_field_system_prompt(language: str, visual_cue: str, action: dict[str, Any] | None=None) -> str:
    cue_rules_en = {'none': 'Image 1 has no visual annotation aid. Localize the target or action receiver from the screenshot and supplied action evidence.', 'bbox': 'Image 1 contains a blue rectangle around the independently generated action region. Identify the smallest complete independent UI element represented by that region; do not drift to a nearby or more salient element outside it.', 'actionscope_visual': 'Image 1 shows the complete screenshot with the ActionScope boundary. Use that boundary and the original numeric action evidence together. There is no local crop or visual click locator.', 'actionscope_visual_crop': 'Image 1 shows the complete screenshot with the ActionScope boundary. Image 2 is the frozen adaptive crop derived from that scope. There is no visual click locator; use the original numeric action evidence. Treat ActionScope as the direct interaction receiver: when it covers a large card or row and the numeric point is on passive content such as its title, image, price, badge, metadata, or description, name the whole card or row and its shared action. Select a child only when it is a visibly independent affordance with a distinct direct action.'}
    cue_rules_zh = {'none': '图1中没有视觉标注辅助。请根据截图和给定动作证据定位目标或动作接收区域。', 'bbox': '图1中的蓝色矩形标出独立生成的动作区域。请识别该区域所代表的最小完整独立 UI 元素，不得漂移到框外相邻或更显眼的元素。', 'actionscope_visual': '图1显示完整截图和 ActionScope 边界。请同时使用该边界和原始数值动作证据；本变体没有局部裁剪或可视化点击定位臂。', 'actionscope_visual_crop': '图1显示完整截图和 ActionScope 边界，图2是按冻结规则从该区域生成的自适应裁剪。本变体没有可视化点击定位臂，请使用原始数值动作证据。ActionScope 表示动作的直接接收者：若它覆盖一个大卡片或整行，且数值动作点落在标题、图片、价格、标签、元数据、描述等没有独立操作的内容属性上，target 必须命名整张卡片或整行，purpose 必须描述该容器共享的直接动作。只有具备清晰独立边界且功能不同的子控件才可作为 target。'}
    action = action or {}
    if str(action.get('kind') or '').lower() == 'type' and visual_cue == 'actionscope_visual':
        cue_rules_en[visual_cue] = 'Image 1 is the single post-TYPE screenshot with the final ActionScope boundary. Use the visible entered text, field-local label, placeholder, focus state, exact input payload, and ActionScope together to identify the receiving editable field. There is no before-action image, local crop, or artificial point marker.'
        cue_rules_zh[visual_cue] = '图1是唯一的 TYPE 输入后截图，并显示最终 ActionScope 边界。请结合可见输入文本、字段自身的 label、placeholder、焦点状态、真实输入 payload 和 ActionScope，识别实际接收文本的可编辑字段。本路由没有动作前图、局部裁剪图或人工点击点标记。'
    cue_rule_en = cue_rules_en[visual_cue] + ' The target and purpose must refer to that same element. Do not output or mention annotation marks, coordinates, or regions.'
    cue_rule_zh = cue_rules_zh[visual_cue] + ' target 与 purpose 必须指向同一元素。输出中不得提及标记、坐标或区域。'
    if str(action.get('kind') or '').lower() == 'type':
        typed_text = str(action.get('text') or '')
        exact_purpose = type_purpose(language, typed_text)
        if language == 'zh':
            return f'你是严格、保守的手机 GUI TYPE 动作标注员。只返回合法 JSON：\n{{"screen_description":{{"current_page":"...","action_relevant_screen_info":"..."}},"action_description":{{"action_ui_target":"...","action_purpose":"..."}}}}\n\n图1是 TYPE 输入完成后的屏幕，也是判断当前页面、实际接收文本字段和可见输入结果的主要证据。context 只用于恢复严格前一步页面和动作，冲突时以图1为准。\n{cue_rule_zh}\ncurrent_page 简短具体地识别当前 app、页面、弹窗或面板。\naction_relevant_screen_info 描述与本次输入相关的当前可见页面状态；可以如实包含图1中可见的本次输入文本，这不属于泄漏，也不得因为文本与 payload 相同而删去。\naction_ui_target 必须具体命名实际接收文本的输入框、可编辑区域或字段，并保留字段 label、placeholder、所属表单或页面区域；不得把输入文本本身当作字段名称。多个输入框同时可见时，以 ActionScope 内的字段自身证据为准，不从其他字段借用角色。\naction_purpose 必须严格写成 {json.dumps(exact_purpose, ensure_ascii=False)}，逐字符保留真实输入文本，不添加句号或解释。程序会再次确定性覆盖该字段以保证完全一致。\n四个字段都不得提及坐标、bbox、边界框或标注样式。不要输出 Markdown、解释或额外字段。字段值使用中文。'
        return f'You are a strict and conservative mobile GUI TYPE-action annotator. Return only valid JSON:\n{{"screen_description":{{"current_page":"...","action_relevant_screen_info":"..."}},"action_description":{{"action_ui_target":"...","action_purpose":"..."}}}}\n\nImage 1 is the screen after TYPE and is the primary evidence for the current page, the field that received the text, and the visible input result. Context is used only for the strict previous page and action; trust Image 1 when they conflict.\n{cue_rule_en}\nKeep current_page concise and specific to the current app, page, dialog, or panel.\naction_relevant_screen_info describes visible current state relevant to this input. It may faithfully include the typed text when that text is visible in Image 1; matching the payload is not leakage and must not be redacted for that reason.\naction_ui_target must specifically name the input field, editable region, or form field that received the text, preserving its field label, placeholder, form, or page region. Do not use the typed text itself as the field name. When multiple fields are visible, use evidence attached to the field inside ActionScope and do not borrow a role from another field.\naction_purpose must be exactly {json.dumps(exact_purpose, ensure_ascii=False)}. Preserve the real input text character for character and add no period or explanation. The program will deterministically overwrite this field again to guarantee exactness.\nNone of the four fields may mention coordinates, bbox, bounding boxes, or annotation marks. Do not output Markdown, explanations, or extra fields. Use English field values.'
    if visual_cue in {'actionscope_visual_crop'}:
        image_evidence_zh = '图1是当前页面与结构的主要证据，图2是 Stage 2 动作区域的局部放大证据；若存在图3，图3只能用于确认本动作直接造成的清晰变化。context 只作历史参考，冲突时以图1和图2为准。不得根据图3独有内容改写图1页面。'
        image_evidence_en = 'Image 1 is the primary page and structural evidence, and Image 2 is a local enlarged view of the Stage-2 action region. If Image 3 exists, use it only to confirm a clear immediate effect caused by this action. Context is historical reference only; trust Images 1 and 2 when they conflict. Never rewrite Image 1 fields from Image 3-only content.'
    else:
        image_evidence_zh = '图1是当前动作目标和当前页面的主要视觉证据；context 只作历史参考，冲突时以图1为准。图2如有，只能用于确认本动作直接造成的清晰变化。不得根据图2独有内容改写图1页面。'
        image_evidence_en = 'Image 1 is the primary visual evidence for the current page and action target. Context is historical reference only; trust Image 1 when they conflict. If Image 2 exists, use it only to confirm a clear immediate effect caused by this action. Never rewrite Image 1 fields from Image 2-only content.'
    geometry_rules_zh = {'backdrop_with_foreground': '区域教师已将该目标判为带前景挖洞的背景层。蓝框只是背景层的外包框，框内弹窗、菜单、文件夹、应用图标或按钮不是本动作目标。若动作后图显示前景层消失，应将 target 写成前景外背景/空白处，并将 purpose 写成关闭或退出该前景状态。', 'surface_with_overlays': '区域教师已将该目标判为带独立悬浮控件的大型底层表面。蓝框只是底层表面的外包框；除非红色定位中心直接命中悬浮控件，否则不得把框内更显眼的悬浮按钮当成 target。', 'full_surface': '区域教师已将该目标判为完整连续功能面；可将整个表面作为 target，不要无依据缩到其中的装饰文字或图标。', 'uniform_rect': '区域教师已将该目标判为普通单功能矩形；优先识别该矩形直接代表的完整元素。', 'foreground_region': '区域教师已确认动作点落在当前最上层前景内容上。必须描述该前景层内被框选的元素，不得漂移到底层页面。'}
    geometry_rules_en = {'backdrop_with_foreground': "The region teacher classified the target as a backdrop with a foreground hole. The blue rectangle is only the backdrop's outer support; popup, menu, folder, app icon, or button content inside it is not the action target. If the after image shows the foreground disappearing, name the outside backdrop/blank area and describe dismissing or exiting that foreground state.", 'surface_with_overlays': "The region teacher classified the target as a large underlying surface with independent overlay controls. The blue rectangle is only the surface's outer support. Do not select a salient floating control inside it unless the red locator center directly hits that control.", 'full_surface': 'The region teacher classified the target as a complete continuous functional surface. The whole surface may be the target; do not shrink to decorative text or an icon without evidence.', 'uniform_rect': 'The region teacher classified the target as an ordinary single-function rectangle. Identify the complete element directly represented by that rectangle.', 'foreground_region': 'The region teacher confirmed that the action point is on topmost foreground content. Describe the boxed foreground element and do not drift to the underlying page.'}
    geometry_rule_zh = geometry_rules_zh.get(str(None), '')
    geometry_rule_en = geometry_rules_en.get(str(None), '')
    receiver_rule_zh = ''
    receiver_rule_en = ''
    if language == 'zh':
        return f'你是严格、保守的手机 GUI 标注员。只返回合法 JSON：\n{{"screen_description":{{"current_page":"...","action_relevant_screen_info":"..."}},"action_description":{{"action_ui_target":"...","action_purpose":"..."}}}}\n\n{image_evidence_zh}\n{geometry_rule_zh}\n{receiver_rule_zh}\ncurrent_page 简短具体。action_relevant_screen_info 只描述与动作相关的可见页面信息，不直接命名动作目标或目的。\naction_ui_target 必须是动作实际作用的具体可见 UI 元素或功能一致的完整容器；保留可见名称、字段标签、选项值和必要的所属区域，避免只写按钮、图标、卡片、输入框等泛称。\n大卡片/整行归属规则优先于局部内容语义：动作点若落在卡片内的标题、图片、价格、标签、规格、元数据或描述上，而该局部内容没有独立可点击边界和不同功能，则 action_ui_target 必须是完整卡片/整行，action_purpose 必须描述该卡片/整行的共享直接动作；不得把内容属性臆造为筛选、价格、标签或局部详情操作。只有明确具有独立操作功能的子按钮、菜单、开关或图标例外。\naction_purpose 只描述截图、context 和给定动作支持的直接功能，不猜测隐藏状态、未来结果或长期任务意图。\nCLICK 使用 0-1000 动作点；TYPE 使用真实输入文本和输入后图；SWIPE 使用 0-1000 起终点与物理运动方向。\n对于 SWIPE，action_purpose 必须明确写“向上滑动”“向下滑动”“向左滑动”或“向右滑动”，方向只表示起点到终点的物理运动。不得只写“向上/向下滚动”或混用页面内容移动方向。程序会根据起终点直接规范化该方向，不因方向措辞重试模型。\n{cue_rule_zh}\n四个字段都不得出现坐标、bbox、边界框或点击位置。TYPE 输入完成后截图中真实可见的文本可以如实出现在屏幕相关字段，但不得把输入文本本身当作 action_ui_target 的字段名。不要输出 Markdown、解释或额外字段。字段值使用中文。'
    return f'You are a strict and conservative mobile GUI annotator. Return only valid JSON:\n{{"screen_description":{{"current_page":"...","action_relevant_screen_info":"..."}},"action_description":{{"action_ui_target":"...","action_purpose":"..."}}}}\n\n{image_evidence_en}\n{geometry_rule_en}\n{receiver_rule_en}\nKeep current_page concise and specific. action_relevant_screen_info describes only visible information relevant to the action without directly naming the target or purpose.\naction_ui_target must identify the concrete visible UI element or complete functionally uniform container actually affected by the action. Preserve visible names, field labels, option values, and necessary containing regions; avoid generic target names such as button, icon, card, or input field alone.\nLarge-card/row ownership has priority over local content semantics: when the point lands on a title, image, price, badge, specification, metadata, or description inside a card or row and that local content has no independent clickable boundary and distinct function, action_ui_target must be the complete card or row and action_purpose must state its shared direct action. Do not invent filtering, price, tag, or local-detail actions for passive attributes. Only a clearly independent child button, menu, switch, or icon is exempt.\naction_purpose states only the immediate function supported by the screenshot, context, and given action. Do not infer hidden state, future results, or long-term intent.\nCLICK uses the normalized 0-1000 action point; TYPE uses the real input text and post-type image; SWIPE uses normalized start/end points and the physical movement direction.\nFor SWIPE, action_purpose must explicitly say Swipe upward, Swipe downward, Swipe leftward, or Swipe rightward. The direction means only the physical movement from start to end. Do not use ambiguous scroll up/down wording or mix it with content movement. The program deterministically normalizes this phrase from the trajectory and never retries the model for direction wording.\n{cue_rule_en}\nNone of the four fields may mention coordinates, bbox, bounding box, or click position. For TYPE, text visibly present in the post-input screenshot may be reported faithfully in screen-related fields, but the typed text itself must not be used as the action_ui_target field name. Do not output Markdown, explanation, or extra fields. Use English field values.'

def system_prompt(language: str, visual_cue: str, action: dict[str, Any] | None=None, field_mode: str='action_only') -> str:
    action = action or {}
    if field_mode == 'screen_only':
        action_kind = str(action.get('kind') or '')
        if language == 'zh':
            if action_kind == 'type':
                image_rule = '图1是未经修改的 TYPE 输入后完整截图；按 Pipeline 1.3 的 TYPE 单图路由，不提供局部裁剪。'
            else:
                image_rule = '图1是未经修改的动作前完整截图；本路由不提供局部裁剪。'
            type_rule = 'TYPE 输入后截图中真实可见的输入文本可以如实写入屏幕相关信息。' if action_kind == 'type' else ''
            return f'你是严格、保守的手机 GUI 屏幕事实标注员。只返回合法 JSON：\n{{"current_page":"...","action_relevant_screen_info":"..."}}\n\n{image_rule}仅提供这一张完整原图，不提供后续结果图或局部放大图，不叠加人工框、点或轨迹。结合结构化动作数据判断哪些页面信息相关；数值坐标为 0–1000 归一化坐标，仅用于定位，不是可见页面内容。动作文本和历史 context 不能证明当前图中不可见的内容。\ncurrent_page 必须简短具体。action_relevant_screen_info 只描述当前截图中与给定动作相关的可见页面事实，不直接命名动作目标或目的，不推测隐藏状态或未来结果。截图是主要证据，context 只作次要历史参考，冲突时以截图为准。{type_rule}\n不得提及坐标、bbox、ActionScope、裁剪、放大图或标注方式。不得输出动作目标、动作目的、Markdown、解释或额外字段。字段值使用中文。'
        if action_kind == 'type':
            image_rule = "Image 1 is the unmodified post-TYPE full screenshot. Pipeline 1.3's TYPE single-image route supplies no local crop."
        else:
            image_rule = 'Image 1 is the unmodified action-before full screenshot. This route supplies no local crop.'
        type_rule = 'Text genuinely visible in the post-TYPE screenshot may be reported faithfully.' if action_kind == 'type' else ''
        return f'You are a strict and conservative mobile-GUI screen-fact annotator. Return only valid JSON:\n{{"current_page":"...","action_relevant_screen_info":"..."}}\n\n{image_rule} This is the only image: no additional result image, local enlargement, or artificial box, point, or trajectory is supplied. Use the structured action data to determine relevant page information. Numeric coordinates are normalized to 0–1000 and are localization hints, not visible page content. Action text and historical context do not establish facts that are not visible in this image.\nKeep current_page concise and specific. action_relevant_screen_info describes only currently visible page facts relevant to the supplied action. Do not directly name the action target or purpose, and do not infer hidden state or future results. Screenshots are primary evidence and context is secondary history; trust screenshots when they conflict. {type_rule}\nDo not mention coordinates, bbox, ActionScope, cropping, enlargement, or annotation methods. Do not output a target, purpose, Markdown, explanation, or extra fields. Use English field values.'
    prompt = _four_field_system_prompt(language, visual_cue, action)
    if field_mode != 'action_only':
        raise ValueError(f'unsupported field_mode {field_mode!r}')
    full_schema = '{"screen_description":{"current_page":"...","action_relevant_screen_info":"..."},"action_description":{"action_ui_target":"...","action_purpose":"..."}}'
    action_schema = '{"action_ui_target":"...","action_purpose":"..."}'
    prompt = prompt.replace(full_schema, action_schema)
    prompt = '\n'.join((line for line in prompt.splitlines() if 'current_page' not in line and 'action_relevant_screen_info' not in line))
    prompt = prompt.replace('四个字段', '两个动作字段').replace('None of the four fields', 'Neither action field')
    if language == 'zh':
        return prompt + '\n本次是 TELL-Curator 动作字段隔离通道。只返回顶层 action_ui_target 和 action_purpose 两个字段；不得返回 screen_description 或任何屏幕字段。'
    return prompt + "\nThis is TELL-Curator's action-field isolation pass. Return only the two top-level fields action_ui_target and action_purpose; do not return screen_description or any screen field."

def evidence(row: dict[str, Any], action: dict[str, Any], bbox: list[int] | None=None, include_numeric_scope: bool=False) -> dict[str, Any]:
    result = {'context': row.get('input', {}).get('context') or {}, 'action': action}
    if include_numeric_scope and bbox is not None:
        result['action_scope_bbox_1000'] = bbox
    return result

def extract_json(text: str, *, field_mode: str='action_only') -> dict[str, Any]:
    cleaned = str(text or '').strip()
    cleaned = re.sub('^```(?:json)?\\s*', '', cleaned, flags=re.I)
    cleaned = re.sub('\\s*```$', '', cleaned)
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search('\\{.*\\}', cleaned, flags=re.S)
        if not match:
            raise
        payload = json.loads(match.group(0))
    if field_mode == 'screen_only':
        payload = payload.get('screen_description', payload)
        required = ('current_page', 'action_relevant_screen_info')
    elif field_mode == 'action_only':
        payload = payload.get('action_description', payload)
        required = ('action_ui_target', 'action_purpose')
    else:
        raise ValueError(f'unsupported field_mode {field_mode!r}')
    if not isinstance(payload, dict):
        raise ValueError('response is not a JSON object')
    result = {key: str(payload.get(key) or '').strip() for key in required}
    missing = [key for key, value in result.items() if not value]
    if missing:
        raise ValueError('empty fields: ' + ', '.join(missing))
    return result

def validate_output_language(payload: dict[str, Any], language: str, field_mode: str='action_only') -> None:
    key = 'action_relevant_screen_info' if field_mode == 'screen_only' else 'action_purpose'
    value = str(payload[key])
    if language == 'zh' and (not re.search('[\\u3400-\\u9fff]', value)):
        raise ValueError(f'wrong_output_language: {key} must be Chinese')
    if language == 'en' and (not re.search('[A-Za-z]', value)):
        raise ValueError(f'wrong_output_language: {key} must be English')

def validate_no_marker_pollution(payload: dict[str, Any], field_mode: str) -> None:
    if field_mode == 'screen_only':
        keys = ('current_page', 'action_relevant_screen_info')
    elif field_mode == 'action_only':
        keys = ('action_ui_target', 'action_purpose')
    else:
        screen = payload.get('screen_description') or {}
        action = payload.get('action_description') or {}
        payload = {**screen, **action}
        keys = ('current_page', 'action_relevant_screen_info', 'action_ui_target', 'action_purpose')
    hits = [key for key in keys if STRICT_MARKER_RE.search(str(payload.get(key) or ''))]
    if hits:
        raise ValueError('marker_pollution:' + ','.join(hits))

def fingerprint(row: dict[str, Any], variant: str, bbox: list[int] | None, visual_cue: str, model: str, field_mode: str='action_only') -> str:
    payload = {'prompt_version': prompt_version(visual_cue, str(action_of(row).get('kind') or '')), 'model': model, 'variant': variant, 'id': row['id'], 'image': row.get('image'), 'image_after': row.get('image_after'), 'context': row.get('input', {}).get('context'), 'action': action_of(row), 'bbox': bbox, 'visual_cue': visual_cue, 'output_language_validation': OUTPUT_LANGUAGE_VALIDATION_VERSION, 'field_mode': field_mode}
    if field_mode == 'screen_only':
        payload['screen_evidence_revision'] = 'clean_full_image'
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode('utf-8')).hexdigest()

def request_one(row: dict[str, Any], *, variant: str, bbox: list[int] | None, api_key: str, max_side: int, jpeg_quality: int, timeout: int, retries: int, visual_cue: str, model: str, field_mode: str='action_only') -> dict[str, Any]:
    source_action = dict((row.get('metadata') or {}).get('converted_action') or {})
    action = action_of(row)
    language = language_of(row)
    primary, secondary, image_mode = select_images(row, action)
    if not primary.is_file():
        raise FileNotFoundError(primary)
    if field_mode not in {'screen_only', 'action_only'}:
        raise ValueError('Expected screen_only or action_only')
    visual_cue = 'none' if field_mode == 'screen_only' else 'actionscope_visual' if action.get('kind') == 'type' else 'actionscope_visual_crop'
    if field_mode == 'screen_only':
        secondary = None
    if bbox is None:
        raise ValueError('Final ActionScope is required')
    primary_image_url = image_data_url(primary, max_side, jpeg_quality) if field_mode == 'screen_only' else visual_cue_data_url(primary, bbox, max_side, 'actionscope_visual')
    primary_label = 'Image 1: unmarked primary screenshot.' if field_mode == 'screen_only' else 'Image 1: full primary screenshot with the ActionScope boundary.'
    content = [{'type': 'text', 'text': 'Input evidence:\n' + json.dumps(evidence(row, action, bbox=bbox, include_numeric_scope=field_mode == 'action_only'), ensure_ascii=False, indent=2)}, {'type': 'text', 'text': primary_label}, {'type': 'image_url', 'image_url': {'url': primary_image_url}}]
    semantic_crop_box = None
    if field_mode == 'action_only' and action.get('kind') != 'type':
        local_url, semantic_crop_box = stage2_bbox_crop_data_url(primary, bbox, max_side)
        content.extend([{'type': 'text', 'text': 'Image 2: frozen adaptive crop derived from the complete ActionScope.'}, {'type': 'image_url', 'image_url': {'url': local_url}}])
        if secondary is not None:
            content.extend([{'type': 'text', 'text': 'Image 3: optional immediate-result evidence.'}, {'type': 'image_url', 'image_url': {'url': image_data_url(secondary, max_side, jpeg_quality)}}])
    started = time.perf_counter()
    last_transport_error = ''
    last_content_error = ''
    for attempt in range(1, retries + 1):
        try:
            attempt_content = list(content)
            if last_content_error:
                expected_language = 'Chinese' if language == 'zh' else 'English'
                attempt_content.append({'type': 'text', 'text': f'The previous response failed validation ({last_content_error}). Return every explanatory field in {expected_language}, while preserving visible UI names verbatim when needed. Return one valid JSON object only.'})
            with requests.Session() as session:
                session.trust_env = False
                response = session.post(ENDPOINT, headers={'Authorization': f'Bearer {api_key}', 'Content-Type': 'application/json'}, json={'model': model, 'messages': [{'role': 'system', 'content': system_prompt(language, visual_cue, action, field_mode)}, {'role': 'user', 'content': attempt_content}], 'temperature': 0, 'max_tokens': 700, 'enable_thinking': False, 'response_format': {'type': 'json_object'}}, timeout=timeout)
            response.raise_for_status()
            envelope = response.json()
            raw = str(envelope['choices'][0]['message'].get('content') or '')
            parsed = extract_json(raw, field_mode=field_mode)
            if action.get('kind') == 'type' and field_mode != 'screen_only':
                typed = str(action.get('text') or '')
                target = parsed['action_ui_target']
                if payload_used_as_target_name(target, typed):
                    raise ValueError('type_payload_leak:action_ui_target')
                parsed['action_purpose'] = type_purpose(language, typed)
            swipe_normalization = None
            if action.get('kind') == 'scroll' and field_mode != 'screen_only':
                purpose = parsed['action_purpose']
                normalized_purpose, swipe_normalization = normalize_swipe_purpose(purpose, source_action, language)
                parsed['action_purpose'] = normalized_purpose
            validate_output_language(parsed, language, field_mode)
            validate_no_marker_pollution(parsed, field_mode)
            return {'id': row['id'], 'variant': variant, 'request_fingerprint': fingerprint(row, variant, bbox, visual_cue, model, field_mode), 'model': model, 'prompt_version': ('TELL-Curator-screen' if field_mode == 'screen_only' else prompt_version(visual_cue, str(action.get('kind') or ''))) + f'_{field_mode}' + '', 'field_mode': field_mode, 'language': language, 'action_type': str(action.get('kind') or ''), 'image_mode': image_mode, 'image': str(primary), 'image_after': str(secondary) if secondary else None, 'action_bbox_1000': bbox, 'visual_cue': visual_cue, 'output_language_validation': OUTPUT_LANGUAGE_VALIDATION_VERSION, 'swipe_direction_normalization_version': NORMALIZATION_VERSION if action.get('kind') == 'scroll' else None, 'swipe_direction_normalization': swipe_normalization, 'semantic_crop_bbox_1000': semantic_crop_box, 'semantic_visual_route': 'type_post_single_full_actionscope' if action.get('kind') == 'type' and visual_cue == 'actionscope_visual' else 'default', 'output': parsed, 'raw_response': raw, 'usage': envelope.get('usage') or {}, 'attempt': attempt, 'elapsed_seconds': round(time.perf_counter() - started, 3)}
        except (requests.RequestException, KeyError, IndexError) as exc:
            last_transport_error = f'{type(exc).__name__}: {exc}'
            if attempt < retries:
                time.sleep(min(20.0, 1.5 ** attempt + random.random()))
        except (json.JSONDecodeError, TypeError, ValueError, OverflowError) as exc:
            last_content_error = f'{type(exc).__name__}: {exc}'
            if attempt < retries:
                time.sleep(min(8.0, 1.25 ** attempt + random.random()))
    raise RuntimeError(last_content_error or last_transport_error or 'request retries exhausted')

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--field-mode', choices=('screen_only', 'action_only'), required=True, help='TELL-Curator requires separate screen and action passes.')
    parser.add_argument('--input-jsonl', type=Path, required=True)
    parser.add_argument('--bbox-jsonl', type=Path)
    parser.add_argument('--output-jsonl', type=Path, required=True)
    parser.add_argument('--errors-jsonl', type=Path, required=True)
    parser.add_argument('--report-json', type=Path, required=True)
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('--api-key-file', type=Path, default=None)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--timeout', type=int, default=180)
    parser.add_argument('--retries', type=int, default=4)
    parser.add_argument('--max-image-side', type=int, default=1200)
    parser.add_argument('--jpeg-quality', type=int, default=85)
    parser.add_argument('--no-resume', action='store_true')
    args = parser.parse_args()
    args.variant = args.field_mode
    args.visual_cue = 'none' if args.field_mode == 'screen_only' else 'actionscope_visual_crop'
    args.type_visual_cue = 'none' if args.field_mode == 'screen_only' else 'actionscope_visual'
    if not os.getenv('TEACHER_API_BASE_URL'):
        raise ValueError('Set TEACHER_API_BASE_URL before running annotation.')
    api_key = os.getenv('TEACHER_API_KEY') or (args.api_key_file.read_text(encoding='utf-8').strip() if args.api_key_file else '')
    if not api_key:
        raise ValueError('Set TEACHER_API_KEY or provide --api-key-file.')
    rows = read_jsonl(args.input_jsonl)
    bboxes = bbox_index(args.bbox_jsonl)
    rows = [row for row in rows if str(row['id']) in bboxes]
    if not rows:
        raise SystemExit('no rows selected')
    for path in (args.output_jsonl, args.errors_jsonl, args.report_json):
        path.parent.mkdir(parents=True, exist_ok=True)
    if args.no_resume:
        args.output_jsonl.write_text('', encoding='utf-8')
        args.errors_jsonl.write_text('', encoding='utf-8')
    existing_rows = read_jsonl(args.output_jsonl)
    existing = {str(row['id']): row for row in existing_rows if row.get('variant') == args.variant}
    pending = []
    invalidated = 0
    for row in rows:
        identifier = str(row['id'])
        row_visual_cue = routed_visual_cue(row, args.visual_cue, args.type_visual_cue)
        expected = fingerprint(row, args.variant, bboxes.get(identifier), row_visual_cue, args.model, args.field_mode)
        cached = existing.get(identifier)
        if cached and cached.get('request_fingerprint') == expected:
            continue
        if cached:
            invalidated += 1
            existing.pop(identifier, None)
        pending.append(row)
    lock = threading.Lock()
    failures: list[dict[str, Any]] = []
    started = time.perf_counter()
    mode = 'a' if args.output_jsonl.exists() else 'w'
    with args.output_jsonl.open(mode, encoding='utf-8') as output, args.errors_jsonl.open('a', encoding='utf-8') as errors, concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(request_one, row, variant=args.variant, bbox=bboxes.get(str(row['id'])), api_key=api_key, max_side=args.max_image_side, jpeg_quality=args.jpeg_quality, timeout=args.timeout, retries=args.retries, visual_cue=routed_visual_cue(row, args.visual_cue, args.type_visual_cue), model=args.model, field_mode=args.field_mode): row for row in pending}
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            row = futures[future]
            try:
                result = future.result()
                existing[str(row['id'])] = result
                with lock:
                    output.write(json.dumps(result, ensure_ascii=False) + '\n')
                    output.flush()
            except Exception as exc:
                failure = {'id': row['id'], 'variant': args.variant, 'error': f'{type(exc).__name__}: {exc}'}
                failures.append(failure)
                with lock:
                    errors.write(json.dumps(failure, ensure_ascii=False) + '\n')
                    errors.flush()
            if index % 25 == 0 or index == len(futures):
                print(json.dumps({'variant': args.variant, 'done': index, 'scheduled': len(futures), 'failures': len(failures)}), flush=True)
    ordered = [existing[str(row['id'])] for row in rows if str(row['id']) in existing]
    with args.output_jsonl.open('w', encoding='utf-8') as handle:
        for row in ordered:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    with args.errors_jsonl.open('w', encoding='utf-8') as handle:
        for row in failures:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    report = {'status': 'pass' if len(ordered) == len(rows) and (not failures) else 'incomplete', 'variant': args.variant, 'model': args.model, 'prompt_version': sorted({row['prompt_version'] for row in ordered}), 'visual_cue': args.visual_cue, 'type_visual_cue': args.type_visual_cue, 'field_mode': args.field_mode, 'marker_guard': 'strict_retry', 'pipeline_version': PIPELINE_VERSION, 'visual_cue_by_action': {action_type: sorted({row['visual_cue'] for row in ordered if row['action_type'] == action_type}) for action_type in sorted({row['action_type'] for row in ordered})}, 'selected_rows': len(rows), 'bbox_rows': sum((str(row['id']) in bboxes for row in rows)), 'cached_rows': len(rows) - len(pending), 'invalidated_cache_rows': invalidated, 'attempted_this_run': len(pending), 'output_rows': len(ordered), 'failures': len(failures), 'actions': dict(Counter((row['action_type'] for row in ordered))), 'elapsed_seconds': round(time.perf_counter() - started, 3)}
    args.report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
if __name__ == '__main__':
    main()

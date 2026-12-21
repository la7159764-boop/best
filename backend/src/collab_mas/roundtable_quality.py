"""Validation and presentation helpers for the live laboratory roundtable."""
from __future__ import annotations

import re
from typing import Any

from . import council
from .weekly_budget import parse_hours

_RESOURCE_PATTERNS = {
    "实验室": re.compile(r"没有实验室|无实验室|(?:去不?了|不能去|无法进入)实验室|(?:不用|无需|不依赖)实验室"),
    "付费资源": re.compile(r"不(?:付费|花钱)|没有预算|零预算"),
    "GPU": re.compile(r"(?:没有|没有可用的|无)(?:显卡|GPU|算力)", re.I),
}
_WEEKEND_OFF = re.compile(
    r"(周末|周六(?:和|、)?周日|周六日|双休)[^，。；！？]{0,10}"
    r"(值班|加班|没空|没(?:有)?时间|不可用|不能|无法|排满|上班|休息)"
    r"|只能在?工作日|仅工作日|周末不可用"
)
_WEEKEND_ON = re.compile(r"周末(?:又|现在)?(?:可以|可用|有空)")
_TOPIC_RE = re.compile(r"科研|实验|实验室|论文|保研|推免|夏令营|复试|实习|求职|就业|面试|工程|项目|跨考|留学|考研|课程|时间|院校")
_CLARIFICATION = re.compile(r"请(?:你)?(?:问|先补充|提供|告诉|确认)|想(?:先)?确认|需要你先")
_ACTION = re.compile(r"建议|可以先|优先|先完成|请先(?:核对|查阅|完成|比较)|需要先(?:学习|验证|准备)|停损|止损|验收|暂停|暂缓")
_OFF_TOPIC = re.compile(r"做手工|看电影|做菜|听音乐|烹饪|画画")
_UNANSWERED = re.compile(r"待确认|未解决|需要补充|尚不明确|尚未确定|还需厘清")
_NEGATION_CLAUSE = re.compile(r"不要|不安排|不再|不可用|避免|取消|暂停|暂缓|不占用|无需|不能|没有时间|不依赖|别按")


def _factual_text(text: str) -> str:
    kept = []
    for sentence in re.split(r"[。；;！？!?\n]", text or ""):
        fact = re.split(r"如果|假如|假设|倘若|要是", sentence, maxsplit=1)[0].strip()
        if fact:
            kept.append(fact)
    return "；".join(kept)


def extract_constraints(text: str, *, allow_exceeding_max: bool = False) -> dict[str, Any]:
    result: dict[str, Any] = {}
    hours = parse_hours(text, max_hours=168.0 if allow_exceeding_max else 40.0)
    if hours is not None:
        result["weeklyHours"] = hours
        result["hoursOverridden"] = True
        if hours == 0:
            result["suspended"] = True
    factual = _factual_text(text)
    excluded = [label for label, pattern in _RESOURCE_PATTERNS.items() if pattern.search(factual)]
    if excluded:
        result["excludedResources"] = excluded
    for clause in re.split(r"[，；,]", factual):
        if _WEEKEND_OFF.search(clause):
            result["weekendUnavailable"] = True
        elif _WEEKEND_ON.search(clause):
            result["weekendUnavailable"] = False
    outcomes = council.extract_outcomes(factual)
    if outcomes:
        result["completedOutcomes"] = outcomes
    return result


def update_constraints(current: dict[str, Any], text: str) -> None:
    updates = extract_constraints(text)
    extra = list(current.get("extraConstraints") or [])
    if "weeklyHours" in updates:
        if updates["weeklyHours"] == 0:
            extra = [item for item in extra if item != "暂无可用时间"] + ["暂无可用时间"]
            current["suspended"] = True
        else:
            extra = [item for item in extra if item != "暂无可用时间"]
            current.pop("suspended", None)
    if "excludedResources" in updates:
        merged_res = list(dict.fromkeys([
            *current.get("excludedResources", []), *updates["excludedResources"],
        ]))
        updates["excludedResources"] = merged_res
        for resource in merged_res:
            tag = f"不依赖{resource}"
            if tag not in extra:
                extra.append(tag)
    if "weekendUnavailable" in updates:
        extra = [item for item in extra if not re.search(r"周末|工作日|周中|双休", item)]
        if updates["weekendUnavailable"]:
            extra.extend(["仅工作日", "周末不可用"])
        else:
            extra.append("周末可用")
    if "completedOutcomes" in updates:
        merged_outcomes = list(dict.fromkeys([
            *current.get("completedOutcomes", []), *updates["completedOutcomes"],
        ]))
        updates["completedOutcomes"] = merged_outcomes
        for item in merged_outcomes:
            tag = f"已有成果：{item}"
            if tag not in extra:
                extra.append(tag)
    current.update(updates)
    if extra:
        current["extraConstraints"] = list(dict.fromkeys(extra))


def constraint_conditions(config: dict[str, Any], effective: dict[str, Any]) -> list[str]:
    hours = effective["weeklyHours"] if effective.get("weeklyHours") is not None else config["weeklyHours"]
    conditions = [f"每周可投入 {hours:g} 小时"]
    if hours == 0 or effective.get("suspended"):
        conditions.append("暂无可用时间（暂停新任务安排）")
    if effective.get("weekendUnavailable"):
        conditions.append("仅工作日（周末不可用）")
    conditions.extend(f"不依赖{resource}" for resource in effective.get("excludedResources", []))
    conditions.extend(f"已有成果：{item}" for item in effective.get("completedOutcomes", []))
    return conditions


def generation_message(text: str, config: dict[str, Any], effective: dict[str, Any]) -> str:
    if not effective:
        return text
    conditions = constraint_conditions(config, effective)
    for extra in effective.get("extraConstraints", []):
        if extra not in conditions and not any(extra in c for c in conditions):
            conditions.append(extra)
    latest = "，".join(conditions)
    hours = effective["weeklyHours"] if effective.get("weeklyHours") is not None else config["weeklyHours"]
    if hours == 0:
        return (
            f"{text}\n学生最新约束（覆盖此前资料）：{latest}。"
            "当前可用时间为 0 小时，请先暂停原计划，不安排新任务，仅提示确认下次恢复时段与核对已有成果。"
        )
    return (
        f"{text}\n学生最新约束（覆盖此前资料）：{latest}。"
        f"请围绕最新问题，给出总计不超过 {int(round(float(hours) * 60))} 分钟的可执行任务、明确时长分配与验收结果。"
    )


def feedback_issue(text: str, effective: dict[str, Any]) -> str | None:
    if _CLARIFICATION.search(text[:60]) and not _ACTION.search(text):
        return "clarification"
    if _OFF_TOPIC.search(text):
        return "off_topic"
    if not effective:
        return None
    hours_active = bool(effective.get("hoursOverridden")) or effective.get("weeklyHours") == 0
    budget_hours = effective.get("weeklyHours")
    weekend_off = bool(effective.get("weekendUnavailable")) or any(
        tag in (effective.get("extraConstraints") or []) for tag in ("仅工作日", "周末不可用")
    )
    no_lab = "实验室" in effective.get("excludedResources", []) or "不依赖实验室" in (effective.get("extraConstraints") or [])
    for clause in re.split(r"[，,。；;！？\n]", text or ""):
        if _NEGATION_CLAUSE.search(clause):
            continue
        if hours_active and budget_hours is not None:
            stated = parse_hours(clause, max_hours=168.0)
            if stated is not None and stated > float(budget_hours) + 1e-6:
                return "old_budget"
        if no_lab and re.search(r"去实验室|进入实验室|使用实验室|到实验室", clause):
            return "excluded_resource"
        if weekend_off and re.search(r"周末|周六|周日|星期六|星期日", clause):
            return "weekend_unavailable"
    if hours_active and budget_hours is not None:
        if council.task_minutes(text) > float(budget_hours) * 60.0 + 0.001:
            return "over_budget"
        if float(budget_hours) == 0.0 and not re.search(r"暂停|暂缓|先确认|无需|不安排", text or ""):
            return "suspended_violation"
    return None


def highlights(text: str) -> dict[str, Any]:
    parts = [m for m in re.finditer(r"[^。！？\n]+[。！？]?", text) if len(m.group().strip()) >= 8][:2]
    if not parts:
        return {}
    return {
        "headline": parts[0].group().strip()[:100],
        "highlights": [m.group().strip()[:110] for m in parts],
        "highlightSpans": [
            {"start": len(text[:m.start()].encode("utf-16-le")) // 2,
             "end": len(text[:m.end()].encode("utf-16-le")) // 2,
             "text": m.group(), "kind": "key_point"}
            for m in parts
        ],
    }


def recommend_teachers(roles: list[dict[str, Any]], profile: dict[str, Any]) -> list[dict[str, Any]]:
    text = " ".join(str(profile.get(attr, "")) for attr in ("goal", "background", "courses"))
    cues = set(_TOPIC_RE.findall(text))
    result = []
    for role in roles:
        if role["type"] != "teacher":
            continue
        specialty = role["expertise"]
        shared = sorted(cues.intersection(_TOPIC_RE.findall(specialty + role.get("knowledgeBoundary", ""))))
        reason = (f"你提到{'、'.join(shared)}，这位导师可以从{specialty}角度回应。"
                  if shared else f"按当前学业阶段提供补充视角。该导师负责{specialty}，背景中尚无明确的直接匹配。")
        result.append({"id": role["id"], "name": role["name"], "expertise": specialty,
                       "reason": reason, "score": min(0.98, 0.5 + 0.12 * len(shared))})
    return sorted(result, key=lambda item: item["score"], reverse=True)


def recommend_questions(profile: dict[str, Any]) -> list[str]:
    major = str(profile.get("major") or "本专业")
    hours = profile.get("weeklyHours") or 8
    goal = str(profile.get("goal") or "").strip(" 。！？!?　")
    goal_parts = [s.strip() for s in re.split(r"[。！？；\n]+", goal) if s.strip()]
    goal_text = "。".join(goal_parts)
    opening = (f"我的目标是「{goal_text}」。每周有 {hours:g} 小时，第一周应该先做什么？"
               if goal_text else f"我目前学习{major}，每周有 {hours:g} 小时，怎样确定未来四周的优先级？")
    return [opening, f"结合{major}的基础，哪些任务应该优先验证，哪些可以延后？",
            "如何用一个可检查的成果判断当前方向是否值得继续？",
            "还有哪些条件和资料需要先核实？"]


def has_unresolved_questions(board: dict[str, Any], replies: list[dict[str, Any]]) -> bool:
    return bool(board.get("disagreement") or board.get("open") or any(
        _CLARIFICATION.search(str(reply.get("text", ""))) or
        _UNANSWERED.search(str(reply.get("text", ""))) or
        _OFF_TOPIC.search(str(reply.get("text", "")))
        for reply in replies
    ))

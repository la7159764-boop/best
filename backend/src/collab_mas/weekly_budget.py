"""Recognize explicit, factual changes to weekly availability. Keep weeklyBudget.ts in sync."""

import re

_NUM = r"(?:[0-9]+(?:\.[0-9]+)?|[零一二两三四五六七八九十]{1,3}|半)"
_HOURS = rf"({_NUM})\s*(?:个(半)?)?(?:小时|[hH](?![A-Za-z]))(半)?"
_PREFIX = (
    r"(?:每周|一周|一星期|每星期|本周|这周|周预算|目前|现在|改为|改成|降到|减少到|缩到|只剩|仅剩)"
    r"(?:可用|可投入|可安排|可留出|只能|只剩|只有|仅有|最多|大约|可以|能|投入|安排|时间|预算|改为|改成|降到|减少到|缩到|剩下|还剩|有|留出|约|为|是|共|用|：|:|\s)*"
)
# Captures:
#   1/2/3/4 = number of evenings, duration, "个半" suffix, trailing "半" suffix
#   5/6/7   = weekly total, "个半" suffix, trailing "半" suffix
_BUDGET = re.compile(
    rf"{_PREFIX}(?:(?:工作日|周中|周末)\s*)?({_NUM})个?晚上[，, ]*(?:各|每晚|每个晚上)\s*{_HOURS}|{_PREFIX}{_HOURS}"
)
_DIGITS = "零一二三四五六七八九"


def _number(raw: str) -> float:
    if raw == "半":
        return 0.5
    if raw[0].isascii():
        return float(raw)
    raw = raw.replace("两", "二")
    if "十" in raw:
        tens, ones = raw.split("十", 1)
        if len(tens) > 1 or len(ones) > 1 or "十" in ones:
            return -1
        return (_DIGITS.index(tens) if tens else 1) * 10 + (_DIGITS.index(ones) if ones else 0)
    return _DIGITS.find(raw) if len(raw) == 1 else -1


def parse_hours(text: str, *, max_hours: float = 40.0) -> float | None:
    """Return the last valid weekly total. Zero suspends planning, None retains prior state."""
    result: float | None = None
    for sentence in re.split(r"[。；;！？!?\n]", text or ""):
        # A hypothetical should not discard a preceding factual clause.
        fact = re.split(r"如果|假如|假设|倘若|要是", sentence, maxsplit=1)[0]
        for match in _BUDGET.finditer(fact):
            prefix = re.split(r"[,，]", fact[:match.start()])[-1]
            if re.search(r"原来|以前|之前|过去|原本|曾经|并非|不是", prefix) and not re.search(
                r"现在|目前|改为|改成|降到|减少到|缩到|只剩|仅剩", match[0]
            ):
                continue
            nights, hours, mid_half, tail_half, total, total_mid_half, total_tail_half = match.groups()
            count = _number(nights) if nights else 1
            base = _number(hours or total)
            if base < 0:
                continue
            has_half = bool(mid_half or tail_half or total_mid_half or total_tail_half)
            duration = base + (0.5 if has_half else 0.0)
            total_hours = duration * count
            if 1 <= count <= 7 and int(count) == count and 0 <= total_hours <= max_hours:
                result = int(total_hours) if total_hours == int(total_hours) else total_hours
    return result

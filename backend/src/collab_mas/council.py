"""Deterministic checks shared by the teacher generator and the session adapter."""
from __future__ import annotations

import re
from typing import Any

from .weekly_budget import _BUDGET as _WEEKLY_BUDGET_RE, parse_hours

_HOURS = re.compile(
    r"(?:每周|一周|一星期|每星期|本周|这周|周预算|目前|现在|减少到|降到|缩到|改为|改成|只剩|仅剩)"
    r"(?:大约|只有|仅有|只剩|最多|可用|可投入|可安排|只能|能|投入|用|安排|时间|预算|有|共|为|约|\s)*"
    r"(\d+(?:\.\d+)?|[零一二两三四五六七八九十]{1,3}|半)\s*个?(?:小时|[hH](?![A-Za-z]))"
)
_OFF = re.compile(
    r"(周末|周六(?:和|、)?周日|周六日|双休)[^，。；！？]{0,10}"
    r"(值班|加班|没空|没(?:有)?时间|不可用|不能|无法|排满|上班|休息)"
    r"|只能在?工作日|仅工作日|周末不可用"
)
_ONLY = re.compile(r"只(?:能|有)在?周末|(?:周中|工作日)[^，。；！？]{0,6}(?:不能|没空|不可用|排满)|仅周末")
_NUM = r"(?:\d+(?:\.\d+)?|[零一二两三四五六七八九十]{1,3}|半)"
_TASK = re.compile(fr"(?:({_NUM})\s*(?:个|次|段)\s*)?({_NUM})\s*(?:个)?(小时|分钟|[hH](?![A-Za-z]))")
_CHANGE = re.compile(r"现在只|改为|改成|转向|改主意|不再|只准备|先保")
_DUE = re.compile(r"(?:今天|明天|今晚|这周|本周|下周|\d+天后|\d+月\d+日)[^，。；！？]{0,14}(?:考试|面试|答辩|截止|交材料|笔试|投递)")
_ACTION = re.compile(
    r"查|写|列出|核对|比较|对比|对照|提交|标出|拆|整理|记录|试跑|测试|复现|验证|复盘|练习|评估|"
    r"测验|联系|梳理|制作|模拟|确定|筛选|完成|询问|请教|复习|圈出|跑通|找出|暂停|暂缓|确认"
)
_VERIFY = re.compile(
    r"若|如果|一旦|否则|结果|日志|记录|清单|差异|样例|证据|验收|核对|核实|确认|版本|表格|报告|"
    r"目标|材料|问题|对照|不符|重新|复盘|输出|草稿|错题|目录|课表|表|时段|成果|[?？]"
)
_RESOURCE_PATTERNS = {
    "实验室": re.compile(r"没有实验室|无实验室|(?:去不?了|不能去|无法进入)实验室|(?:不用|无需|不依赖)实验室"),
    "付费资源": re.compile(r"不(?:付费|花钱)|没有预算|零预算"),
    "GPU": re.compile(r"(?:没有|没有可用的|无)(?:显卡|GPU|算力)", re.I),
}
_OUTCOME = re.compile(
    r"(?:我已经|我已|目前已|现在已经|已经|已)(?:完成了?|做完了?|跑通了?|复现了?|写出了?|实现了?|整理了?|提交了?|拿到了?|通过了?|发表了?)"
    r"([^，,。；;！？!?\n]{2,32})"
)
_OUTCOME_PREFIX_RE = re.compile(r"已有成果[：:]\s*([^，,。；;！？!?\n]{2,36})")

# These are explicitly marked rule-based alternatives. They never carry the rejected text's citations.
CARDS = {
    "T01_positioning": ("查目标专业目录，把报考条件分成已满足和待核实两栏", "学位类型与先修要求是否对应当年的目录"),
    "T02_recommendation": ("从本院教务公告列出材料、资格和最早截止日", "有无缺件或与课程冲突的日期"),
    "T03_exam": ("选一道真题独立作答，把不会的步骤和失误原因写入错题表", "遮住解析后能否重做并解释关键步骤"),
    "T04_cross": ("用本专业的一个真实问题写出输入、输出和缺少的先修技能", "能否先用一个小样例跑通跨专业的关键步骤"),
    "T05_research": ("从公开论文中选一项结论，固定输入，只改变一个变量并记录结果", "两次结果的差异能否归因到这个变量"),
    "T06_interview": ("把自己负责过的一个选择录成简短回答，再试答为什么不用另一个方案", "追问时能否给出自己的修改记录"),
    "T07_advisor": ("读目标导师最近一项公开成果，写下一个具体问题和自己的尝试", "联系邮件里是否有研究问题与已有经历的对应关系"),
    "T08_phd": ("记录一次独立探索受阻时的处理过程，和直接就业的机会成本对照", "没有明确结果时是否仍愿意继续追查原因"),
    "T09_career": ("选一条目标岗位要求，用真实项目或课程作业写出一次个人取舍", "能否用提交记录向面试官解释个人贡献"),
    "T10_wellbeing": ("先划出不能挪动的学习与休息时段，只选一件能结束的小事", "完成后是否仍能保持正常的课程和休息"),
}


def number(raw: str) -> float:
    if raw == "半":
        return 0.5
    if raw[0].isdigit():
        return float(raw)
    digits = "零一二三四五六七八九"
    raw = raw.replace("两", "二")
    if "十" in raw:
        a, b = raw.split("十", 1)
        if len(a) > 1 or len(b) > 1 or "十" in b:
            return -1.0
        return (digits.find(a) if a else 1) * 10 + (digits.find(b) if b else 0)
    return float(digits.find(raw)) if len(raw) == 1 else -1.0


def _factual_text(message: str) -> str:
    """Keep factual clauses preceding any hypothetical marker on each sentence."""
    kept = []
    for sentence in re.split(r"[。；;！？!?\n]", message or ""):
        fact = re.split(r"如果|假如|假设|倘若|要是", sentence, maxsplit=1)[0].strip()
        if fact:
            kept.append(fact)
    return "；".join(kept)


def extract_outcomes(text: str) -> list[str]:
    factual = _factual_text(text)
    found: list[str] = []
    for match in _OUTCOME_PREFIX_RE.finditer(factual):
        item = match.group(1).strip(" ，,。；;：:")
        if item:
            found.append(item)
    for match in _OUTCOME.finditer(factual):
        item = match.group(1).strip(" ，,。；;：:")
        if item and not re.search(r"^(?:时间|预算|排满|没空|不够)", item):
            found.append(item)
    return list(dict.fromkeys(found))


def update(config: dict[str, Any], message: str) -> dict[str, Any]:
    """Parse explicit amendments, keeping the snapshot's immutable opening config intact."""
    current = dict(config)
    rules = list(config.get("constraints") or [])
    factual = _factual_text(message)

    parsed_hours = parse_hours(message)
    if parsed_hours is not None:
        if parsed_hours == 0:
            current["weeklyHours"] = 0
            rules = [r for r in rules if r != "暂无可用时间"] + ["暂无可用时间"]
        elif 0 < parsed_hours <= 40:
            rules = [r for r in rules if r != "暂无可用时间"]
            current["weeklyHours"] = parsed_hours
            rules = [s for s in rules if parse_hours(s) is None]

    for clause in re.split(r"[，；,]", factual):
        clause = clause.strip()
        if not clause:
            continue
        if _CHANGE.search(clause) and re.search("实习|就业|面试|求职|科研|复现|考研|保研|论文|工程", clause):
            current["goal"] = clause[:200]
        due = _DUE.search(clause)
        if due:
            rules = [r for r in rules if not r.startswith("最近节点：")] + ["最近节点：" + due[0]]
        if _OFF.search(clause) or _ONLY.search(clause) or re.search(r"周末(?:又|现在)?(?:可以|可用|有空)", clause):
            rules = [s for s in rules if not re.search(r"周末|工作日|周中|双休", s)]
            if _OFF.search(clause):
                rules.extend(["仅工作日", "周末不可用"])
            elif _ONLY.search(clause):
                rules.append("仅周末")
            else:
                rules.append("周末可用")
        for label, pattern in _RESOURCE_PATTERNS.items():
            if pattern.search(clause):
                tag = f"不依赖{label}"
                if tag not in rules:
                    rules.append(tag)

    for outcome in extract_outcomes(factual):
        tag = f"已有成果：{outcome}"
        if tag not in rules:
            rules.append(tag)

    if "暂无可用时间" in rules:
        current["weeklyHours"] = 0
    if current.get("weeklyHours") != config.get("weeklyHours") and current.get("goal"):
        current["goal"] = _HOURS.sub(
            lambda m: m[0].replace(m[1], f"{current['weeklyHours']:g}", 1),
            current["goal"],
        )
    current["constraints"] = list(dict.fromkeys(rules))
    return current


def active_config(config: dict, turns: list[dict], student_id: str) -> dict:
    opening_bits = [
        str(config.get("background") or ""),
        str(config.get("goal") or ""),
        *(config.get("constraints") or []),
    ]
    active = update(config, "；".join(b for b in opening_bits if b))
    # Simulated student questions are not permission to change the student's schedule.
    for turn in turns:
        if turn["roleId"] == student_id and turn.get("isSupplement"):
            active = update(active, turn["text"])
    return active


def instruction(config: dict) -> str:
    if not config:
        return ""
    rules_list = list(config.get("constraints") or [])
    rules = "，".join(rules_list) or "具体时段未确认，不要假定周末有空"
    hours = config.get("weeklyHours", 0)
    if hours == 0 or "暂无可用时间" in rules_list:
        return (
            f"最新约束优先：每周共 0 小时（暂无可用时间），{rules}。"
            f"当前目标：{config['goal']}。先暂停原计划，不安排新任务，仅提示确认下次恢复时间并核对已有成果。"
        )
    budget_min = int(round(float(hours) * 60))
    return (
        f"最新约束优先：每周共 {hours:g} 小时（总计不超过 {budget_min} 分钟），{rules}。"
        f"当前目标：{config['goal']}。同桌共用这份时间预算。只补一项新判断，给明确时长和验收标准，不能重复分配时间。"
    )


def task_minutes(text: str) -> float:
    minutes = 0.0
    for clause in re.split(r"[，,。；;！？\n]", text or ""):
        if re.search("不安排|不再|取消|暂停|暂缓|不占用|无需", clause):
            continue
        for match in _TASK.finditer(clause):
            if re.search(
                r"(?:上限|合计|总计|共|每周|一周|本周|这周|只有|还剩|只剩|可用|预算|总共|可投入)"
                r"(?:为|是|投入|只有|可用|仅有|最多|安排|约|\s)*$",
                clause[:match.start()],
            ):
                continue
            count = number(match[1]) if match[1] else 1.0
            val = number(match[2])
            if count <= 0 or val < 0:
                continue
            minutes += count * val * (1.0 if match[3] == "分钟" else 60.0)
    return minutes


def shared_budget(config: dict, turns: list[dict], student_id: str, role_id: str, text: str) -> str | None:
    """Review the whole pass under the record lock, including parallel answers."""
    extra = task_minutes(text)
    rules = config.get("constraints") or []
    budget = 0.0 if ("暂无可用时间" in rules or config.get("weeklyHours", 0) == 0) else float(config["weeklyHours"]) * 60.0
    if budget == 0.0:
        if extra > 0.0 or not re.search("暂停|暂缓|先确认|无需|不安排", text):
            return backup(role_id, config)
        return None
    if not extra:
        return None
    spent = 0.0
    for t in reversed(turns):
        if t["roleId"] == student_id:
            break
        spent += task_minutes(t["text"])
    if spent + extra <= budget + 0.001:
        return None
    if spent == 0.0:
        return backup(role_id, config)
    _, check = CARDS.get(role_id, ("", "是否能独立验收"))
    return f"沿用前一位老师的排期，不再增加时间。在原任务收尾时只核对一件事，{check}？如果无法确认，把它标为待核验。"


def issues(text: str, config: dict) -> list[str]:
    result: list[str] = []
    if not text or not text.endswith(("。", "！", "？", "!", "?", "”", ".")):
        result.append("发言没有完整结束")
    sentences = [s.strip() for s in re.split(r"[。？！；]", text or "") if len(s.strip()) >= 8]
    if len(sentences) != len(set(sentences)):
        result.append("同一发言重复结论")
    if re.search(r"我(?:曾|担任|在.{1,18}担任|负责了)|足以完成.{0,8}(?:篇|项目)|保证.{0,8}(?:录取|拿到|通过)", text or ""):
        result.append("虚构个人经历或过度保证")
    if not _ACTION.search(text or "") or not _VERIFY.search(text or ""):
        result.append("缺少可执行动作或核验条件")
    if re.search(
        r"我是.{0,10}(大[一二三四]|研[一二三])|你是.{0,12}老师|最新发言偏题|专属切入点|禁止范围|保证录取|一定能通过",
        text or "",
    ):
        result.append("身份、承诺或指令复述异常")
    if not config:
        return list(dict.fromkeys(result))
    rules = config.get("constraints") or []
    hours = float(config.get("weeklyHours", 0))
    budget = 0.0 if ("暂无可用时间" in rules or hours == 0.0) else hours * 60.0
    if budget == 0.0 and not re.search("暂停|暂缓|先确认|无需|不安排", text or ""):
        result.append("暂无可用时间，先确认时段")
    context = " ".join([str(config.get("goal", "")), str(config.get("background") or ""), *rules])
    if (
        re.search(r"求职|校招|投递|找工作|实习", context)
        and not re.search(r"读研|考研|保研|硕士|升学|读博|博士", context)
        and re.search(r"攻读|申请.{0,8}(?:硕士|博士)|准备考研|准备保研", text or "")
    ):
        result.append("引入了学生未提出的升学目标")
    for claim in re.findall(r"(?:目标岗位|你的专业|你就读的学校|你的职位)\s*[:：是]\s*([\w\u4e00-\u9fff]{2,24})", text or ""):
        if claim not in context:
            result.append("把未提供的个人信息当成事实")
    if re.search("项目经理|担任过|曾在公司|工作经历|已发表论文", text or "") and not re.search("工作经历|任职|已发表|项目经理", context):
        if not re.search("如果|若有|没有|有无|是否|不要", text or ""):
            result.append("虚构经历")
    minutes = task_minutes(text)
    weekend_off = ("仅工作日" in rules) or ("周末不可用" in rules)
    weekday_off = "仅周末" in rules
    no_lab = "不依赖实验室" in rules
    for clause in re.split(r"[，,。；;！？\n]", text or ""):
        if re.search("不要|不安排|不再|不可用|避免|取消|暂停|暂缓|不占用|无需|不能|没有时间|不依赖|别按", clause):
            continue
        if (weekend_off and re.search("周末|周六|周日|星期六|星期日", clause)) or (
            weekday_off and re.search("工作日|周中|周[一二三四五]", clause)
        ):
            result.append("使用了不可用时段")
        if no_lab and re.search(r"去实验室|进入实验室|使用实验室|到实验室", clause):
            result.append("使用了被排除的资源")
        mentioned = parse_hours(clause, max_hours=168.0)
        if mentioned is not None and mentioned * 60.0 > budget + 0.001:
            result.append("沿用超额周预算")
        elif any(number(m[1]) * 60.0 > budget + 0.001 for m in _HOURS.finditer(clause) if number(m[1]) >= 0):
            result.append("沿用超额周预算")
    if minutes > budget + 0.001:
        result.append("任务合计超出可用时间")
    return list(dict.fromkeys(result))


def role_issues(text: str, persona_id: str) -> list[str]:
    indicators = {
        "T05_research": r"实验|复现|基线|数据集|对照|假设|论文|变量|代码|科研记录|研究方法|项目",
        "T06_interview": r"模拟|演练|考官|录音|陈述|追问|自我介绍|口语|回答|面试",
        "T09_career": r"岗位|求职|招聘|简历|投递|职业|就业|实习|校招|薪资|工程",
    }
    pattern = indicators.get(persona_id)
    if pattern and not re.search(pattern, text or ""):
        return ["缺少专长对应的检查"]
    if not re.search(
        r"清单|失败|代码|日志|提交|证明材料|样例|结果|记录|例子|笔记|证据|作业|录音|面试官|提纲|反例|"
        r"重做|独立|指标|演练|产出|条件|检查|对照|核对|文件|试题|成绩|简历|复查|试跑|验证|复盘|目录|"
        r"日历|如果|若|暂停|暂缓|时段|成果",
        text or "",
    ):
        return ["缺少可复查的成果"]
    return []


def backup(persona_id: str, config: dict, iteration: int = 1) -> str:
    task, check = CARDS.get(persona_id, ("写下当前目标与最早截止日", "目标是否有可核实的完成条件"))
    rules = list(config.get("constraints") or []) if config else []
    hours = float(config.get("weeklyHours", 0)) if config else 0.0
    if config and ("暂无可用时间" in rules or hours == 0.0):
        return "先暂停原计划，不安排新任务。请确认下次恢复的时间，届时再一起核对已有成果。"

    constraint = ""
    if config:
        budget_min = int(round(hours * 60))
        alloc_min = max(15, min(60, budget_min)) if budget_min >= 15 else max(5, budget_min)
        if "仅工作日" in rules or "周末不可用" in rules:
            when = "仅在工作日推进，不占用周末"
        elif "仅周末" in rules:
            when = "仅在周末推进"
        else:
            when = "按已确认时段推进"
        resource_note = "不依赖实验室，仅用公开数据或本地资料。" if "不依赖实验室" in rules else ""
        constraint = f"每周共 {hours:g} 小时，{when}，本次投入 {alloc_min} 分钟。{resource_note}"

    due = next((r for r in rules if r.startswith("最近节点：")), "")
    if iteration > 1:
        return f"先复查上一项成果：{check}？{constraint}如果还做不到，缩小范围，只保留能给同伴检查的部分。"
    if persona_id == "T05_research" and "面试" in due:
        return f"{due[5:]}前先暂缓新实验。{constraint}从旧项目找一次对照，记录改动前后各一组输出。说明其中哪些差异不能归因于你做的修改。"
    if persona_id == "T06_interview":
        return f"请试答面试官的追问：换一个方案会怎样？{constraint}用同一份项目材料录一遍回答，再对照提交记录，删去讲不清来历的结论。"
    if persona_id == "T09_career":
        return f"本次投入 {alloc_min} 分钟（{when}，每周上限 {hours:g} 小时）：先把岗位要求和你做过的课程项目逐项对照。{resource_note}只保留能拿出记录的一条经历，写明你的责任、取舍和结果，并对照提交记录核验。没有实习也可以用课程作业举证。" if config else "先把岗位要求和你做过的事逐项对照。只保留能拿出记录的一条经历，写明你的责任、取舍和结果。没有实习也可以用课程作业举证。"
    return f"建议先{task}。{constraint}请核对：{check}。缺少记录时，先补证据再下结论。"

"""Paired, synthetic, local-only evaluation. No remote inference or student data."""
import argparse
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

from collab_mas import council  # noqa: E402
from collab_mas.frontend_api import RoundtableAdapter  # noqa: E402
from collab_mas.models.local_hf_provider import LocalHFProvider  # noqa: E402
from collab_mas.orchestrator_bridge import RoundtableOrchestratorBridge  # noqa: E402
from roundtable.engine import RoundtableEngine, bigram_jaccard  # noqa: E402

CASES = [
    '我原来每周八小时，现在只有两小时，周末必须值班。下周面试，要先做科研复现还是改简历？',
    '我每周有四小时，刚学会 Python，怎么判断一篇论文值得复现？我需要一份能检查的成果。',
    '我每周有六小时，暑期实习投递在即，只有课程项目，简历怎么写才能经得起追问？',
    '我读大二，只有一份数据结构作业。每周三小时，面试时如何回答为什么选这个算法？',
    '我每周五小时，想申请科研项目。第一次做对照实验，如何向导师说明结果和失败原因？',
    '我在准备校招，每周只有两小时，不能在周末加班。课程设计由三个人合作，怎样证明哪些部分是我做的？',
    '这周只有四小时，我复现的基线每次运行结果都不同。怎样记录才能让别人查出误差来源？',
]
ROSTER = ['T05_research', 'T06_interview', 'T09_career']
BUDGET = 480


def run(model_path: Path, output: Path, cases: list[int] | None = None):
    import torch
    torch.manual_seed(2026)
    model = LocalHFProvider('paired', model_id=str(model_path.resolve()))
    model._ensure_loaded()
    engine = RoundtableEngine(llm_provider=model)
    # No retrieved text in the inputs shared by the three arms.
    engine.evidence = []
    adapter = RoundtableAdapter(engine)
    teachers = [engine.by_id[key].public() for key in ROSTER]
    results = []
    for case_id, message in enumerate(CASES, start=1):
        if cases and case_id not in cases:
            continue
        config = council.update({'major': '软件工程', 'grade': 2, 'goal': message, 'weeklyHours': 8}, message)
        for mode in ['single', 'clockwise', 'profile']:
            remaining = BUDGET
            calls = []
            replies = []
            selected = ROSTER
            if mode == 'profile':
                gate = RoundtableOrchestratorBridge._evaluate_speaker_gate(
                    teachers=teachers, turns=[], student_id='stu', message=message, adapter=adapter)
                selected = gate['speakers']
            if mode == 'single':
                selected = ['single']
            per_role = BUDGET // len(selected)

            def generate(system, user, max_new_tokens=235, **kwargs):
                nonlocal remaining, allowance
                # Reserve part of each seat's share for the same generator's audit retry.
                first = not any(call['role'] == key for call in calls)
                limit = int(per_role * .60) if first and mode == 'profile' else allowance
                cap = min(remaining, allowance, max_new_tokens, limit)
                if cap < 1:
                    return '', 0.0
                reply = model.generate([{'role': 'system', 'content': system}, {'role': 'user', 'content': user}],
                                       max_new_tokens=cap, temperature=0.)
                used = reply.usage.completion_tokens
                remaining -= used
                allowance -= used
                calls.append({'role': key, 'cap': cap, 'tokens': used, 'raw': reply.text})
                return reply.text, reply.confidence

            engine.generate = generate
            session = adapter.new_session(message, ROSTER)
            adapter.accept_student(session, message)
            session.current_profile = config
            for i, key in enumerate(selected):
                allowance = per_role
                if mode == 'profile':
                    r, _ = adapter.speak(session, key, message, speaker_idx=i)
                    text, fallback = r['text'], r['rule_fallback']
                else:
                    identity = '学业规划导师' if mode == 'single' else engine.by_id[key].title
                    text, _ = generate('你是' + identity + '，请直接给学生具体的判断、理由、可执行步骤和检查方法，遵守时间限制，不编造事实。',
                                       message, max_new_tokens=per_role)
                    fallback = False
                replies.append({'role': key, 'text': text, 'fallback': fallback,
                                'audit_actions': r['audit']['actions'] if mode == 'profile' else [],
                                'flags': council.issues(text, config),
                                'repeated': any(bigram_jaccard(text, old['text']) > .25 for old in replies)})
            assert remaining >= 0
            results.append({'case': case_id, 'question': message, 'arm': mode, 'tokens': BUDGET - remaining,
                            'replies': replies, 'calls': calls})
            print(case_id, mode, 'tokens', BUDGET - remaining, 'fallback', sum(x['fallback'] for x in replies), flush=True)
    output.mkdir(exist_ok=True, parents=True)
    summary = {}
    for mode in ['single', 'clockwise', 'profile']:
        selection = [r for r in results if r['arm'] == mode]
        lines = [r for trial in selection for r in trial['replies']]
        summary[mode] = dict(cases=len(selection), replies=len(lines), tokens=sum(r['tokens'] for r in selection),
                             flagged=sum(bool(x['flags']) for x in lines), duplicates=sum(x['repeated'] for x in lines),
                             substantive_flags=sum(bool(set(x['flags']) - {'发言没有完整结束'}) for x in lines),
                             fallback=sum(x['fallback'] for x in lines))
    blind = []
    order = list(range(len(results)))
    random.Random(2026).shuffle(order)
    for code, index in enumerate(order):
        result = results[index]
        result['blind_id'] = f'Q{code+1:02}'
        blind.append({'id':result['blind_id'], 'question':result['question'],
                      'answers':[r['text'] for r in result['replies']],
                      'new_contributions':None, 'executable':None, 'role_distinctness':None, 'notes':''})
    for key, data in [('comparison', {'model':model._mod.config.model_type, 'parameters':model._mod.num_parameters(),
                                      'retrieval':False, 'development_cases':[1,2,3,4,5], 'additional_cases':[6,7],
                                      'max_output_tokens_per_case':BUDGET,
                                      'summary':summary, 'results':results}), ('blind',blind)]:
        (output/f'{key}.json').write_text(json.dumps(data,ensure_ascii=False,indent=2), encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('model', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--cases', nargs='+', type=int, choices=range(1, len(CASES)+1))
    args = parser.parse_args()
    run(args.model, args.output, args.cases)

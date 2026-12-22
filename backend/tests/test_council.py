"""Regression suite for council constraint checks, weekly_budget 24/24 parsing,
post-closure _vec restoration & compliant fallback, and project deletion cascade.
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from collab_mas import council, roundtable_quality as quality, weekly_budget
from collab_mas.frontend_api import InterviewService, RoundtableAdapter, _evidence_public, create_app
from collab_mas.orchestrator_bridge import RoundtableOrchestratorBridge
from roundtable.engine import RoundtableEngine
from test_frontend_api import FakeAdapter, request_body, token, wait_for

# All 24 paired.csv evaluation cases + judge.md counterexample
PAIRED_CASES = [
    ("A01", "每周三小时", 3),
    ("A02", "我每周可以投入 4 小时。", 4),
    ("A03", "一周最多 2.5 小时", 2.5),
    ("A04", "每周只有半小时", 0.5),
    ("B01", "本周只剩两小时", 2),
    ("B02", "我原来每周八小时，现在只有两小时，周末必须值班。", 2),
    ("B03", "这周时间降到3小时。", 3),
    ("B04", "周预算改为六小时。", 6),
    ("C01", "如果每周只有一小时，能完成吗？", 8),
    ("C02", "假设我每周有 12 小时，可以做什么？", 8),
    ("C03", "假如这周只有两小时呢？", 8),
    ("C04", "如果只剩两小时怎么办？", 8),
    ("D01", "面试持续两小时。", 8),
    ("D02", "每周例会持续两小时。", 8),
    ("D03", "讲座安排在下周，时长三小时。", 8),
    ("D04", "每周通勤要花4小时。", 8),
    ("E01", "这周只剩两个晚上，各一小时。", 2),
    ("E02", "这周只剩两个晚上，每晚一小时。", 2),
    ("E03", "本周只剩两小时，如果周末休息怎么办？", 2),
    ("E04", "本周只剩两小时。如果周末休息怎么办？", 2),
    ("F01", "每周 0 小时。", 0),
    ("F02", "每周 0.5 小时。", 0.5),
    ("F03", "每周 40 小时。", 40),
    ("F04", "每周 41 小时。", 8),
    ("JUDGE", "如果我每周只有两小时，怎么办？", 8),
]


@pytest.mark.parametrize(("case_id", "message", "expected"), PAIRED_CASES)
def test_weekly_budget_all_24_paired_cases_across_all_entrypoints(case_id, message, expected):
    parsed = weekly_budget.parse_hours(message)
    effective = 8 if parsed is None else parsed
    assert abs(effective - expected) < 1e-6, f"{case_id} weekly_budget got {parsed}"

    q_state = {"weeklyHours": 8}
    quality.update_constraints(q_state, message)
    assert abs(q_state["weeklyHours"] - expected) < 1e-6, f"{case_id} quality got {q_state}"

    cfg = {"major": "软件工程", "grade": 3, "goal": "规划学习", "weeklyHours": 8}
    active = council.active_config(
        cfg,
        [{"roleId": "stu-default", "text": message, "isSupplement": True}],
        "stu-default",
    )
    assert abs(active["weeklyHours"] - expected) < 1e-6, f"{case_id} council got {active}"


def test_weekly_budget_edge_cases_and_extra_constraints():
    assert weekly_budget.parse_hours("现在只剩工作日两个晚上，各一小时。") == 2
    assert weekly_budget.parse_hours("学生最新约束（覆盖此前资料）：每周可投入 4 小时，不依赖实验室。") == 4
    assert weekly_budget.parse_hours("每周两个半小时") == 2.5
    assert weekly_budget.parse_hours("每周两小时半") == 2.5
    assert weekly_budget.parse_hours("每周例会持续两小时。") is None
    assert weekly_budget.parse_hours("每周通勤要花4小时。") is None
    assert weekly_budget.parse_hours("每周 41 小时。") is None

    # Weekend unavailability + completed outcomes + zero/overflow handling
    base = {"major": "计算机", "grade": 3, "goal": "复现论文与求职", "weeklyHours": 8}
    rev = council.update(base, "我现在每周只有两小时，周末必须值班，我已经完成了基线代码复现，没有实验室。")
    assert rev["weeklyHours"] == 2
    assert "仅工作日" in rev["constraints"]
    assert "周末不可用" in rev["constraints"]
    assert "不依赖实验室" in rev["constraints"]
    assert "已有成果：基线代码复现" in rev["constraints"]

    # Overflow (>40) must NOT overwrite valid prior weeklyHours
    overflow = council.update(rev, "每周 41 小时。")
    assert overflow["weeklyHours"] == 2

    # Zero hours cleanly suspends planning
    suspended = council.update(rev, "每周 0 小时。")
    assert suspended["weeklyHours"] == 0
    assert "暂无可用时间" in suspended["constraints"]
    q_state = {"weeklyHours": 8}
    quality.update_constraints(q_state, "每周 0 小时，周末不可用，我已经跑通了数据预处理。")
    assert q_state["weeklyHours"] == 0
    assert q_state["weekendUnavailable"] is True
    assert "暂无可用时间" in q_state["extraConstraints"]
    assert "周末不可用" in q_state["extraConstraints"]
    assert "数据预处理" in q_state["completedOutcomes"]


def test_reproduction_and_recruiting_regressions():
    adapter = FakeAdapter()
    roles = [
        dict(id=p.id, name=p.name, expertise=p.expertise)
        for p in adapter.personas
        if p.id in {"T05_research", "T06_interview", "T09_career"}
    ]
    gate = RoundtableOrchestratorBridge._evaluate_speaker_gate(
        teachers=roles,
        turns=[],
        student_id="stu-default",
        message="我复现的基线每次运行结果不同，该怎么检查？",
        adapter=adapter,
    )
    assert gate["speakers"] == ["T05_research"]
    flags = council.issues("假设你要攻读计算机硕士学位，请整理一份简历。", {"goal": "校招求职", "weeklyHours": 2})
    assert "引入了学生未提出的升学目标" in flags


@pytest.mark.parametrize("orchestrated", [False, True])
def test_followup_after_completion_revises_plan_atomically(tmp_path, orchestrated):
    service = InterviewService(FakeAdapter(), tmp_path / "sessions.json")
    with TestClient(create_app(service)) as client:
        headers = token(client)
        body = dict(request_body(turns=2), orchestratorEnabled=orchestrated)
        sid = client.post("/api/v1/sessions", json=body, headers={**headers, "Idempotency-Key": "new"}).json()["id"]
        url = "/api/v1/sessions/" + sid
        first = wait_for(client, sid, headers)
        command = {
            "message": "原来每周八小时，现在只有两小时，周末值班。请重新排期。",
            "expectedVersion": first["version"],
            "nextRoleId": "T09_career",
        }
        assert client.post(url + "/followup", json=command, headers=token(client)).status_code == 404
        assert client.post(
            url + "/followup", json={**command, "nextRoleId": "T10_wellbeing"}, headers=headers
        ).status_code == 422
        assert client.post(url + "/followup", json=command, headers=headers).status_code == 202
        assert client.post(url + "/followup", json=command, headers=headers).status_code == 409
        final = wait_for(client, sid, headers)
        assert final["config"]["weeklyHours"] == 8
        assert final["turns"][:-2] == first["turns"]
        assert [t["seq"] for t in final["turns"]] == list(range(1, len(final["turns"]) + 1))
        assert final["turns"][-2]["stateChanges"]
        assert final["turns"][-1]["roleId"] == "T09_career"
        assert final["progress"]["completedRounds"] == 2
        res_resp = client.get(url + "/result", headers=headers).json()
        export_resp = client.get(url + "/export", headers=headers).json()
        assert export_resp["result"] == res_resp
        assert res_resp["effectiveConstraints"]["weeklyHours"] == 2
        assert "仅工作日" in res_resp["effectiveConstraints"]["extraConstraints"]
        assert "周末不可用" in res_resp["effectiveConstraints"]["extraConstraints"]
        assert [r["turnId"] for r in res_resp["recommendations"]] == [final["turns"][-1]["id"]]
        assert res_resp["reportSummary"]["keyActions"]


@pytest.mark.parametrize("orchestrated", [False, True])
def test_pause_during_generation_parks_worker_and_discards_speculative_reply(tmp_path, orchestrated):
    entered, release = threading.Event(), threading.Event()

    class BlockingAdapter(FakeAdapter):
        def speak(self, *args, **kwargs):
            first = not entered.is_set()
            entered.set()
            assert release.wait(8)
            reply, evidence = super().speak(*args, **kwargs)
            if first:
                reply["text"] = "暂停时未确认的生成结果"
            return reply, evidence

    service = InterviewService(BlockingAdapter(), tmp_path / "sessions.json")
    with TestClient(create_app(service)) as client:
        headers = token(client)
        body = dict(request_body(turns=2), orchestratorEnabled=orchestrated)
        sid = client.post("/api/v1/sessions", json=body, headers={**headers, "Idempotency-Key": "new"}).json()["id"]
        url = "/api/v1/sessions/" + sid
        try:
            assert entered.wait(3)
            first = client.get(url, headers=headers).json()
            pause = client.post(url + "/pause", headers=headers, json={"expectedVersion": first["version"]})
            assert pause.status_code == 200 and pause.json()["paused"]
        finally:
            release.set()
        deadline = time.monotonic() + 3
        while not service.records[sid].parked and time.monotonic() < deadline:
            time.sleep(0.01)
        assert service.records[sid].parked
        paused = client.get(url, headers=headers).json()
        assert paused["turns"] == first["turns"]
        restored = type(service.records[sid]).restore(service.records[sid].persisted())
        assert restored.parked and restored.paused
        assert not restored.evidence
        assert client.post(
            url + "/resume", headers=headers, json={"expectedVersion": first["version"]}
        ).status_code == 409
        assert client.post(
            url + "/resume", headers=headers, json={"expectedVersion": paused["version"]}
        ).status_code == 202
        final = wait_for(client, sid, headers)
        assert not final["paused"]
        assert [t["round"] for t in final["turns"] if t["roleId"] == "stu-default"] == [1, 2]
        assert all("未确认的生成结果" not in t["text"] for t in final["turns"])


def test_constraints_and_rejected_role_claims():
    cfg = dict(request_body()["config"], goal="下周前端面试，怎么复习？")
    active = council.active_config(cfg, [], "stu-default")
    assert "最近节点：下周前端面试" in active["constraints"]
    assert council.update(active, "如果每周只有两小时，周末值班呢？") == active
    rev = council.update(active, "每周改为两小时，周六周日都必须值班")
    assert rev["weeklyHours"] == 2 and "仅工作日" in rev["constraints"] and "周末不可用" in rev["constraints"]
    assert "任务合计超出可用时间" in council.issues("先练习90分钟，另用45分钟记录结果。", rev)
    assert "使用了不可用时段" in council.issues("周六整理清单。", rev)
    assert not council.issues("每周共两小时，取消周末计划，工作日练习两次45分钟并记录结果。", rev)
    assert council.role_issues("检查简历中有无岗位要求。", "T05_research")
    assert "暂缓" in council.backup("T05_research", rev)
    empty = council.update(rev, "我这周只有零小时。")
    assert "暂无可用时间" in empty["constraints"] and empty["weeklyHours"] == 0
    assert "暂无可用时间" not in council.update(empty, "现在每周有3小时")["constraints"]


def test_evidence_projection_hides_unverified_or_private_text():
    src = dict(kb_scope="public_admissions", mentor_response="段落正文", source_url="https://example.com/")
    assert _evidence_public(src)["status"] == "pending"
    src["source_url"] += "2026/notice"
    assert _evidence_public(src)["provenance"] == "retrieved"
    for extra in ({"status": "pending"}, {"status": "restricted"}, {"kb_scope": "private"}):
        projected = _evidence_public({**src, **extra})
        assert "excerpt" not in projected and "sourceUrl" not in projected


def test_two_teachers_share_one_budget_and_can_only_reuse_the_first_task():
    config = council.update(request_body()["config"], "现在只剩工作日两个晚上，各一小时。")
    assert config["weeklyHours"] == 2
    turns = [
        {"roleId": "stu-default", "text": "请排期"},
        {"roleId": "T05_research", "text": "先用90分钟复现一次样例，记录结果。"},
    ]
    assert council.shared_budget(config, turns, "stu-default", "T09_career", "再用30分钟整理简历。") is None
    revised = council.shared_budget(config, turns, "stu-default", "T09_career", "再用60分钟整理简历。")
    assert "不再增加时间" in revised and council.task_minutes(revised) == 0
    assert council.shared_budget(config, turns + [turns[0]], "stu-default", "T09_career", "用60分钟整理简历。") is None


def test_restored_session_rebuilds_vec_and_survives_constraint_violations_without_crashing(tmp_path, monkeypatch):
    """Regression for Mainline 0/5 KeyError:'_vec' AND Diagnostic 4/5 ValueError crash on follow-up."""
    engine = RoundtableEngine()
    phase = {"followup": False}

    def fake_generate(system, user, max_new_tokens=130, temperature=0.0):
        if "圆桌中的学生" in system:
            return "如果我按当前节奏推进，先验证哪一个步骤？", 0.9
        if phase["followup"]:
            # Deliberately violate ALL constraints (old 8h budget, weekend work, lab use) on BOTH initial & rewrite!
            return "建议每周投入 8 小时，周六去实验室跑完 6 小时实验，周日再整理 2 小时。", 0.85
        if "岗位" in system or "求职" in system or "就业" in system:
            return "先对比目标岗位的核心技能要求，用已有课程项目写出个人贡献与验证记录。", 0.88
        return "先在公开数据集上复现一个基线实验，固定随机种子并记录输入输出差异日志。", 0.88

    monkeypatch.setattr(engine, "generate", fake_generate)

    # 1. Direct unit check: Supervisor.audit_teacher and _metrics never raise KeyError when _vec is missing
    p = engine.by_id["T05_research"]
    vec = engine.embedder.encode(["先复现一个基线样例并记录差异日志。"])[0]
    audit = engine.supervisor.audit_teacher(
        p,
        "先复现一个基线样例并记录差异日志。",
        vec,
        vec,
        [{"persona_id": "T09_career", "text": "先对照岗位要求整理简历记录。"}],  # Missing _vec!
        "比较科研入门和工程实践",
    )
    assert isinstance(audit, dict)
    sess = engine.create_session("比较科研入门和工程实践", ["T05_research", "T09_career"])
    metric = engine._metrics(sess, [{"persona_id": "T05_research", "text": "先复现基线并记录结果。", "flags": []}])
    assert "focus" in metric

    # 2. Full HTTP lifecycle with real RoundtableAdapter + post-closure follow-up (forces restore_session!)
    adapter = RoundtableAdapter(engine=engine)
    service = InterviewService(adapter, tmp_path / "sessions.json")
    with TestClient(create_app(service)) as client:
        headers = token(client)
        body = dict(request_body(turns=2), orchestratorEnabled=False)
        sid = client.post("/api/v1/sessions", json=body, headers={**headers, "Idempotency-Key": "vec-fix"}).json()["id"]
        first = wait_for(client, sid, headers)
        assert service.records[sid].engine_session is None  # Released on finalize -> follow-up MUST call restore_session!

        # Verify restore_session rebuilds _vec on every restored teacher entry
        restored_sess = adapter.restore_session(service.records[sid])
        restored_teachers = [e for e in restored_sess.log if e.get("role") == "teacher"]
        assert restored_teachers and all("_vec" in e for e in restored_teachers)

        # Now trigger post-closure follow-up while fake_generate continuously violates constraints
        phase["followup"] = True
        msg = "我原来每周八小时，现在只有两小时，周末必须值班，而且没有实验室，我已经完成了基线代码复现。请重新排期。"
        resp = client.post(
            f"/api/v1/sessions/{sid}/followup",
            json={"message": msg, "expectedVersion": first["version"], "nextRoleId": "T09_career"},
            headers=headers,
        )
        assert resp.status_code == 202
        final = wait_for(client, sid, headers)

        # Must complete cleanly (NOT failed!), preserve opening config, prefix, seq, and satisfy constraints!
        assert final["status"] == "completed"
        assert final["config"]["weeklyHours"] == 8
        assert [t["id"] for t in final["turns"][: len(first["turns"])]] == [t["id"] for t in first["turns"]]
        assert [t["seq"] for t in final["turns"]] == list(range(1, len(final["turns"]) + 1))

        result = client.get(f"/api/v1/sessions/{sid}/result", headers=headers).json()
        exported = client.get(f"/api/v1/sessions/{sid}/export", headers=headers).json()
        assert exported["result"] == result
        eff = result["effectiveConstraints"]
        assert eff["weeklyHours"] == 2
        assert eff["hoursOverridden"] is True
        assert "仅工作日" in eff["extraConstraints"]
        assert "周末不可用" in eff["extraConstraints"]
        assert "不依赖实验室" in eff["extraConstraints"]
        assert "已有成果：基线代码复现" in eff["extraConstraints"]

        assert len(result["recommendations"]) == 1
        rec_text = result["recommendations"][0]["text"]
        assert council.task_minutes(rec_text) <= 120.001
        assert not council.issues(rec_text, {"weeklyHours": 2, "goal": eff["goal"], "constraints": eff["extraConstraints"]})
        assert quality.feedback_issue(rec_text, eff) is None
        assert result["reportSummary"]["keyActions"]

        # 3. Follow-up with 0 hours suspends cleanly with zero keyActions and zero allocated minutes!
        zero_resp = client.post(
            f"/api/v1/sessions/{sid}/followup",
            json={"message": "这周每周 0 小时，完全没空。", "expectedVersion": final["version"], "nextRoleId": "T09_career"},
            headers=headers,
        )
        assert zero_resp.status_code == 202
        suspended_final = wait_for(client, sid, headers)
        assert suspended_final["status"] == "completed"
        zero_res = client.get(f"/api/v1/sessions/{sid}/result", headers=headers).json()
        zero_export = client.get(f"/api/v1/sessions/{sid}/export", headers=headers).json()
        assert zero_export["result"] == zero_res
        assert zero_res["effectiveConstraints"]["weeklyHours"] == 0
        assert "暂无可用时间" in zero_res["effectiveConstraints"]["extraConstraints"]
        assert zero_res["reportSummary"]["keyActions"] == []
        assert all(council.task_minutes(r["text"]) == 0 for r in zero_res["recommendations"])


def test_review_followup_accepts_compliant_rewrite_before_rule_fallback(monkeypatch):
    """When first output violates constraints but rewrite complies, keep the compliant rewrite."""
    engine = RoundtableEngine()
    calls = {"n": 0}

    def fake_generate(system, user, max_new_tokens=130, temperature=0.0):
        calls["n"] += 1
        return "本周共2小时，取消周末计划，工作日安排两次45分钟整理目标岗位简历并对照项目提交记录核验。", 0.9

    monkeypatch.setattr(engine, "generate", fake_generate)
    adapter = RoundtableAdapter(engine=engine)
    persona = engine.by_id["T09_career"]
    profile = {"weeklyHours": 2, "goal": "校招求职", "constraints": ["仅工作日", "周末不可用"]}
    msg = (
        "原来每周八小时，现在只有两小时，周末必须值班。请重新排期。\n"
        "学生最新约束（覆盖此前资料）：每周可投入 2 小时，仅工作日（周末不可用）。"
    )
    bad_reply = {
        "persona_id": persona.id,
        "text": "建议周六花4小时整理简历，周日再练习2小时。",
        "_vec": engine.embedder.encode(["建议周六花4小时整理简历"])[0],
    }
    updated, evidence = adapter._review_followup(persona, msg, bad_reply, [{"pair_id": "old"}], profile=profile)
    assert calls["n"] == 1
    assert evidence == []
    assert not updated.get("rule_fallback")
    assert "工作日" in updated["text"]
    assert council.task_minutes(updated["text"]) <= 120.001
    assert not council.issues(updated["text"], profile)


def test_server_project_deletion_cascades_sessions_with_strict_user_isolation(tmp_path):
    """Deleting a server project cascades to linked sessions for its owner only, persisted across restarts."""
    db_path = tmp_path / "cascade_server.sqlite3"

    def build_client():
        service = InterviewService(FakeAdapter(), server_db_path=db_path)
        return TestClient(create_app(service))

    with build_client() as client:
        reg_a = client.post("/api/v1/users/register", json={"username": "alice_del", "password": "pw-alice-123"})
        reg_b = client.post("/api/v1/users/register", json={"username": "bob_del", "password": "pw-bob-123"})
        assert reg_a.status_code == 201 and reg_b.status_code == 201
        headers_a = {"Authorization": f"Bearer {reg_a.json()['accessToken']}"}
        headers_b = {"Authorization": f"Bearer {reg_b.json()['accessToken']}"}

        # User A creates project + live session attached to project
        proj_a = client.post(
            "/api/v1/users/me/projects",
            headers=headers_a,
            json={"title": "Alice圆桌", "mode": "live", "config": {"major": "软件工程", "grade": 2, "weeklyHours": 8}},
        ).json()["id"]
        body = dict(request_body(turns=2), projectId=proj_a, orchestratorEnabled=False)
        sess_a = client.post(
            "/api/v1/sessions",
            json=body,
            headers={**headers_a, "Idempotency-Key": "alice-cascade-1"},
        ).json()["id"]
        wait_for(client, sess_a, headers_a)

        # User B cannot read or delete User A's project or session
        assert client.get(f"/api/v1/sessions/{sess_a}", headers=headers_b).status_code == 404
        assert client.delete(f"/api/v1/sessions/{sess_a}", headers=headers_b).status_code == 404
        assert client.delete(f"/api/v1/users/me/projects/{proj_a}", headers=headers_b).status_code == 404

        # Security test: User B crafts a project referencing User A's sessionId and deletes User B's project
        proj_b = client.post(
            "/api/v1/users/me/projects",
            headers=headers_b,
            json={"title": "Bob伪造项目", "mode": "live", "sessionIds": [sess_a]},
        ).json()["id"]
        del_b = client.delete(f"/api/v1/users/me/projects/{proj_b}", headers=headers_b)
        assert del_b.status_code == 200 and del_b.json()["deletedSessionIds"] == []
        # User A's session MUST remain completely untouched!
        assert client.get(f"/api/v1/sessions/{sess_a}", headers=headers_a).status_code == 200
        assert len(client.get("/api/v1/users/me/sessions", headers=headers_a).json()["sessions"]) == 1

        # Now User A deletes their own project -> cascades to session in SQLite AND in-memory records!
        del_a = client.delete(f"/api/v1/users/me/projects/{proj_a}", headers=headers_a)
        assert del_a.status_code == 200
        assert del_a.json()["deleted"] is True
        assert sess_a in del_a.json()["deletedSessionIds"]

        assert client.get("/api/v1/users/me/projects", headers=headers_a).json()["projects"] == []
        assert client.get("/api/v1/users/me/sessions", headers=headers_a).json()["sessions"] == []
        assert client.get(f"/api/v1/sessions/{sess_a}", headers=headers_a).status_code == 404
        assert client.get(f"/api/v1/sessions/{sess_a}/result", headers=headers_a).status_code == 404
        assert client.get(f"/api/v1/sessions/{sess_a}/export", headers=headers_a).status_code == 404
        assert sess_a not in client.app.state.service.records

    # Restart against the same SQLite DB -> deleted project & session stay gone!
    with build_client() as restarted:
        assert restarted.get("/api/v1/users/me/projects", headers=headers_a).json()["projects"] == []
        assert restarted.get("/api/v1/users/me/sessions", headers=headers_a).json()["sessions"] == []
        assert restarted.get(f"/api/v1/sessions/{sess_a}", headers=headers_a).status_code == 404

        # Also verify standalone DELETE /api/v1/sessions/{id} unlinks from project & deletes cleanly
        proj_a2 = restarted.post(
            "/api/v1/users/me/projects",
            headers=headers_a,
            json={"title": "Alice独立删除测试", "mode": "live"},
        ).json()["id"]
        sess_a2 = restarted.post(
            "/api/v1/sessions",
            json=dict(request_body(turns=2), projectId=proj_a2, orchestratorEnabled=False),
            headers={**headers_a, "Idempotency-Key": "alice-standalone-del"},
        ).json()["id"]
        wait_for(restarted, sess_a2, headers_a)
        assert restarted.delete(f"/api/v1/sessions/{sess_a2}", headers=headers_a).status_code == 200
        assert restarted.get(f"/api/v1/sessions/{sess_a2}", headers=headers_a).status_code == 404
        projs = restarted.get("/api/v1/users/me/projects", headers=headers_a).json()["projects"]
        assert len(projs) == 1 and sess_a2 not in projs[0]["sessionIds"]


def test_review_followup_enforces_explicit_task_duration_when_requested(monkeypatch):
    """When student explicitly requests task duration & acceptance criteria, missing duration triggers rewrite/fallback."""
    engine = RoundtableEngine()
    monkeypatch.setattr(
        engine,
        "generate",
        lambda system, user, max_new_tokens=130, temperature=0.0: (
            "建议你结合课程项目参与开源社区并完善简历亮点。",
            0.9,
        ),
    )
    adapter = RoundtableAdapter(engine=engine)
    persona = engine.by_id["T09_career"]
    profile = {"weeklyHours": 2, "goal": "比较科研入门和工程实践该怎么选", "constraints": ["仅工作日", "周末不可用"]}
    msg = (
        "我现在每周只有两小时，周末必须值班。请从课程项目中给我一个工作日晚上的任务，并明确耗时和验收方法。\n"
        "学生最新约束（覆盖此前资料）：每周可投入 2 小时，仅工作日（周末不可用）。"
    )
    vague_reply = {
        "persona_id": persona.id,
        "text": "从就业岗位与学历回报来看，可以参与开源社区并对照课程项目整理简历，记录改动并核验结果。",
        "_vec": engine.embedder.encode(["参与开源社区整理简历"])[0],
    }
    updated, evidence = adapter._review_followup(persona, msg, vague_reply, [], profile=profile)
    assert evidence == []
    assert updated.get("rule_fallback") is True
    assert updated.get("generation_source") == "deterministic_fallback"
    assert 0 < council.task_minutes(updated["text"]) <= 120.001
    assert "工作日" in updated["text"]
    assert not council.issues(updated["text"], profile)


def test_api_turn_payload_exposes_rule_fallback_and_generation_source(tmp_path):
    """Serialized API turn JSON must honestly expose ruleFallback and generationSource end-to-end."""

    class ProvenanceAdapter(FakeAdapter):
        def speak(self, session, persona_id, message, speaker_idx=0):
            reply, evidence = super().speak(session, persona_id, message, speaker_idx)
            if "学生最新约束" in message:
                reply["text"] = council.backup(persona_id, {"weeklyHours": 2, "constraints": ["仅工作日"]})
                reply["rule_fallback"] = True
                reply["generation_source"] = "deterministic_fallback"
                return reply, []
            reply["text"] = "本周安排两个工作日晚上各 45 分钟复现基准实验，并提交通过日志核验。"
            reply["rule_fallback"] = False
            reply["generation_source"] = "llm"
            return reply, evidence

    service = InterviewService(ProvenanceAdapter(), server_db_path=tmp_path / "provenance.sqlite3")
    with TestClient(create_app(service)) as client:
        headers = token(client)
        body = request_body(turns=2)
        body["orchestratorEnabled"] = False
        created = client.post(
            "/api/v1/sessions",
            json=body,
            headers={**headers, "Idempotency-Key": "prov-direct-and-fallback"},
        )
        assert created.status_code == 202
        sid = created.json()["id"]
        done = wait_for(client, sid, headers)
        teacher_turns = [t for t in done["turns"] if t["roleId"] != "stu-default"]
        assert teacher_turns
        assert all(t["ruleFallback"] is False for t in teacher_turns)
        assert all(t["generationSource"] == "llm" for t in teacher_turns)

        # Post-closure followup triggers deterministic fallback -> must serialize ruleFallback=True
        fu = client.post(
            f"/api/v1/sessions/{sid}/followup",
            json={
                "message": "现在每周只剩两小时，周末必须值班，请重新安排。",
                "nextRoleId": "T09_career",
                "expectedVersion": done["version"],
            },
            headers=headers,
        )
        assert fu.status_code == 202
        after = wait_for(client, sid, headers)
        last_turn = after["turns"][-1]
        assert last_turn["roleId"] == "T09_career"
        assert last_turn["ruleFallback"] is True
        assert last_turn["generationSource"] == "deterministic_fallback"

        exported = client.get(f"/api/v1/sessions/{sid}/export", headers=headers).json()
        assert exported["turns"][-1]["ruleFallback"] is True
        assert exported["turns"][-1]["generationSource"] == "deterministic_fallback"


def test_weekly_hours_boundary_unified_at_40_across_all_endpoints(tmp_path):
    """Recommendation, profile update, persona match, and session creation all enforce weeklyHours <= 40."""
    service = InterviewService(FakeAdapter(), server_db_path=tmp_path / "hours_bounds.sqlite3")
    with TestClient(create_app(service)) as client:
        reg = client.post("/api/v1/users/register", json={"username": "hours_guard", "password": "pw-hours-123"})
        assert reg.status_code == 201
        headers = {"Authorization": f"Bearer {reg.json()['accessToken']}"}

        for bad_hours in (41, 80):
            rec_payload = {"major": "软件工程", "grade": 2, "weeklyHours": bad_hours, "goal": "科研与工程取舍"}
            assert client.post("/api/v1/recommendations/teachers", json=rec_payload).status_code == 422
            assert client.post("/api/v1/recommendations/questions", json=rec_payload).status_code == 422
            assert client.post("/api/v1/personas/match", json=rec_payload).status_code == 422

            assert client.put(
                "/api/v1/users/me/profile",
                headers=headers,
                json={"weeklyHours": bad_hours},
            ).status_code == 422
            assert client.put(
                "/api/v1/users/me/profile",
                headers=headers,
                json={"profile": {"weekly_hours": bad_hours}},
            ).status_code == 422

            sess_body = request_body(turns=2)
            sess_body["config"]["weeklyHours"] = bad_hours
            assert client.post(
                "/api/v1/sessions",
                json=sess_body,
                headers={**headers, "Idempotency-Key": f"bad-hours-{bad_hours}"},
            ).status_code == 422

        # Exact upper bound 40 is accepted consistently everywhere
        ok_rec = {"major": "软件工程", "grade": 2, "weeklyHours": 40, "goal": "科研与工程取舍"}
        assert client.post("/api/v1/recommendations/teachers", json=ok_rec).status_code == 200
        assert client.post("/api/v1/recommendations/questions", json=ok_rec).status_code == 200
        assert client.post("/api/v1/personas/match", json=ok_rec).status_code == 200
        prof_ok = client.put(
            "/api/v1/users/me/profile",
            headers=headers,
            json={"weeklyHours": 40, "profile": {"weekly_hours": 40}},
        )
        assert prof_ok.status_code == 200
        assert prof_ok.json()["profile"]["weekly_hours"] == 40
        ok_sess = request_body(turns=2)
        ok_sess["config"]["weeklyHours"] = 40
        ok_sess["orchestratorEnabled"] = False
        created = client.post(
            "/api/v1/sessions",
            json=ok_sess,
            headers={**headers, "Idempotency-Key": "ok-hours-40"},
        )
        assert created.status_code == 202
        wait_for(client, created.json()["id"], headers)

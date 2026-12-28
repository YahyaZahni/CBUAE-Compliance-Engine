"""The rebuild script must run every step and must not delete what people entered."""
import reproduce


def test_rebuilding_keeps_human_work(tmp_path):
    for name in ("approved/ac01.rego", "review_log.jsonl", "validation/auditor_cases_0a1b2c3d.xlsx", "eval_rules/ac01.rego", "summary.json"):
        p = tmp_path / name
        p.parent.mkdir(exist_ok=True)
        p.write_text("x", encoding="utf-8")
    reproduce.clean(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["approved", "review_log.jsonl", "validation"]
    assert (tmp_path / "validation" / "auditor_cases_0a1b2c3d.xlsx").exists()


def test_every_step_is_run_and_an_llm_only_replayed_if_answers_are_logged():
    for data in ("sample", "public"):
        with_log, without = (" ".join(" ".join(c) for _, entries in reproduce.stages(data, m) for _, commands in entries for c in commands)
                             for m in ("some-model", None))
        for step in ("step3 inputs", "step4", "step5", "step6", "step7", "step8"):
            assert f"cbuae_conformity.{step}" in with_log and f"cbuae_conformity.{step}" in without
        assert "--llm" not in without and "translate" not in without and "evaluate" not in without
    assert "--no-llm" in " ".join(" ".join(c) for _, entries in reproduce.stages("sample", None) for _, commands in entries for c in commands)

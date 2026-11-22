from gx.hintdata.sampling import Selection, Submission, select


def test_rank_window_preserves_shuffle_and_skips_short_problems() -> None:
    config = Selection(
        source="CODEFORCES", seed=42, max_per_problem=2, target_accepted=1, languages="all"
    )
    rows = [
        Submission(
            problem_id=f"codeforces-{problem}A",
            source="CODEFORCES",
            source_submission_id=str(index),
            language="PYTHON",
            verdict="WA",
            code="",
            statement="",
            failing_test=None,
            references=[],
        )
        for problem, count in enumerate((1, 2, 3, 4, 5))
        for index in range(count)
    ]
    ranked = select(rows, config.model_copy(update={"max_per_problem": 3}))
    first_two = select(rows, config.model_copy(update={"rank_from": 1, "rank_to": 2}))
    third = select(rows, config.model_copy(update={"rank_from": 3, "rank_to": 3}))
    assert first_two == select(rows, config)
    assert len(third) == 3
    assert {row.problem_id for row in third} == {"codeforces-2A", "codeforces-3A", "codeforces-4A"}
    assert third == [row for row in ranked if row.key not in {item.key for item in first_two}]

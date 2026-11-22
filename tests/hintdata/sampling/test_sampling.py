from gx.hintdata.sampling import Selection, Submission, select
from gx.hintdata.sampling.ids import codeforces_id


def test_seed_and_problem_limit() -> None:
    config = Selection(
        source="CODEFORCES", seed=42, max_per_problem=2, target_accepted=1, languages="all"
    )
    rows = [
        Submission(
            problem_id=f"codeforces-{problem}A",
            source="CODEFORCES",
            source_submission_id=str(index),
            language="JAVA",
            verdict="WA",
            code="",
            statement="",
            failing_test=None,
            references=[],
        )
        for problem in range(10)
        for index in range(4)
    ]
    queue = select(rows, config)
    assert queue == select(reversed(rows), config)
    assert queue != select(rows, config.model_copy(update={"seed": 43}))
    assert len(queue) == 20
    assert all(sum(other.problem_id == row.problem_id for other in queue) == 2 for row in queue)
    assert codeforces_id("codeforces-1000a") == codeforces_id("1000/A")

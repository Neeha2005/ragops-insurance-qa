import json
import pathlib
from collections import Counter

QS = [json.loads(l) for l in open(pathlib.Path(__file__).resolve().parents[1] / "eval" / "questions.jsonl")]


def test_question_set_meets_assignment_minimums():
    c = Counter(q["category"] for q in QS)
    assert len(QS) >= 50
    assert c["simple"] >= 15 and c["complex"] >= 10 and c["cross"] >= 10
    assert c["exclusion"] >= 5 and c["unanswerable"] >= 5 and c["irrelevant"] >= 5


def test_answerable_questions_have_sources():
    for q in QS:
        if q["answerable"]:
            assert q["sources"] and q["reference_answer"] != "ABSTAIN", q["id"]

"""tests/integration/extraction/main.py's score_medical_history: history items pair on their
values, and agree on the kind only when both the entity and the member are the same, a missing
member being the patient's."""
import importlib.util
from pathlib import Path

MAIN = Path(__file__).resolve().parents[2] / "integration" / "extraction" / "main.py"
_spec = importlib.util.spec_from_file_location("extraction_eval_main", MAIN)
evaluation = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evaluation)


def score(truth: list[dict], extracted: list[dict]) -> dict:
    return evaluation.score_medical_history({"aggregate_medical_history": truth},
                                            {"aggregate_medical_history": extracted})


def history(value: str, member: str | None = None, entity: str = "baseline_condition") -> dict:
    return {"entity": entity, "value": value, **({"member": member} if member else {})}


def test_the_same_member_agrees_on_the_kind() -> None:
    counts = score([history("diabetes", "father")], [history("diabetes", "father")])
    assert (counts["found"], counts["same_kind"]) == (1, 1)


def test_another_member_pairs_but_does_not_agree_on_the_kind() -> None:
    counts = score([history("diabetes", "father")], [history("diabetes", "patient")])
    assert (counts["found"], counts["same_kind"]) == (1, 0)


def test_a_missing_member_is_the_patients() -> None:
    assert score([history("diabetes")], [history("diabetes", "patient")])["same_kind"] == 1
    assert score([history("diabetes", "patient")], [history("diabetes")])["same_kind"] == 1
    assert score([history("diabetes")], [history("diabetes", "mother")])["same_kind"] == 0


def test_items_pair_with_the_same_member_first() -> None:
    truth = [history("diabetes", "patient"), history("diabetes", "father")]
    extracted = [history("diabetes", "father"), history("diabetes", "patient")]
    counts = score(truth, extracted)
    assert (counts["truth"], counts["found"], counts["same_kind"]) == (2, 2, 2)

"""schema: a medical history item is one of the kinds in prompts/_shared.yaml, and member says whose
history it is: the patient when not given, or a relative (other words for one are taken as it). A
mechanism of injury's cause is one of the causes there (other names for one are taken as it), and
its details are optional. A vital sign reading's timing is "earlier" for one taken before it was
said, and left out for one taken now."""
import pytest

from llm_extraction_service import schema


def item(**fields) -> dict:
    return {"entity": "condition", "value": "diabetes", "quotes": [{"text": "he's diabetic", "time": 1.0}], **fields}


def test_member_is_the_patient_when_not_given() -> None:
    items, errors = schema.validate("medical_history", [item()])
    assert errors == [] and items[0]["member"] == "patient"


@pytest.mark.parametrize("said, member", [("father", "father"), ("Dad", "father"), ("mum", "mother"),
                                          ("Sister", "sibling"), ("son", "child"), ("grandmother", "grandparent"),
                                          ("other relative", "other_relative"), ("", "patient")])
def test_a_relative_is_normalized_to_its_member(said: str, member: str) -> None:
    items, errors = schema.validate("medical_history", [item(member=said)])
    assert errors == [] and items[0]["member"] == member


def test_a_spouse_or_unknown_member_is_rejected() -> None:
    items, errors = schema.validate("medical_history", [item(member="spouse"), item(member="neighbour")])
    assert items == [] and len(errors) == 2


def test_family_history_is_a_member_not_a_kind() -> None:
    items, errors = schema.validate("medical_history", [item(entity="family_history")])
    assert items == [] and "not one of" in errors[0]


def mechanism(**fields) -> dict:
    return {"entity": "blunt", "cause": "fall", "quotes": [{"text": "he fell", "time": 1.0}], **fields}


@pytest.mark.parametrize("said, cause", [("fall", "fall"), ("MVC", "vehicle_collision"),
                                         ("motorcycle collision", "vehicle_collision"), ("GSW", "gunshot"),
                                         ("Pedestrian struck", "pedestrian_struck")])
def test_a_mechanisms_cause_is_normalized_to_one_of_the_causes(said: str, cause: str) -> None:
    items, errors = schema.validate("mechanism_of_injury", [mechanism(cause=said, details="from a ladder")])
    assert errors == [] and items[0]["cause"] == cause and items[0]["details"] == "from a ladder"


def test_a_mechanism_needs_a_known_cause_and_details_are_optional() -> None:
    items, errors = schema.validate("mechanism_of_injury", [mechanism(), mechanism(cause="earthquake"),
                                                            mechanism(cause="")])
    assert [it["cause"] for it in items] == ["fall"] and "details" not in items[0]
    assert len(errors) == 2


def reading(**fields) -> dict:
    return {"entity": "saturation", "value": 91, "quotes": [{"text": "sats 91", "time": 1.0}], **fields}


@pytest.mark.parametrize("said, timing", [(None, None), ("current", None), ("now", None), ("earlier", "earlier"),
                                          ("Initial", "earlier"), ("previous", "earlier")])
def test_a_vital_signs_timing_is_left_out_when_taken_now(said, timing) -> None:
    items, errors = schema.validate("vital_signs", [reading(timing=said) if said else reading()])
    assert errors == [] and items[0].get("timing") == timing and ("timing" in items[0]) == (timing is not None)


def test_every_vital_sign_takes_a_timing_and_rejects_an_unknown_one() -> None:
    items, errors = schema.validate("vital_signs", [
        {"entity": "blood_pressure", "systolic": 188, "diastolic": 111, "timing": "earlier",
         "quotes": [{"text": "initial BP was 188 over 111", "time": 1.0}]},
        {"entity": "gcs", "value": 8, "timing": "earlier", "quotes": [{"text": "GCS 8 initially", "time": 1.0}]},
        reading(timing="later")])
    assert [it["timing"] for it in items] == ["earlier", "earlier"]
    assert len(errors) == 1 and "timing 'later'" in errors[0]

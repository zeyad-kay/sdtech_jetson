"""schema: a medical history item is one of the kinds in prompts/_shared.yaml (a baseline condition
or a prior symptom), a substance use's value is "alcohol" for any drink and "tobacco" for any
smoking, and member says whose history it is: the patient when not given, or a relative (other
words for one are taken as it). A mechanism of injury's cause is one of the causes there (other
names for one are taken as it), and its details are optional. A vital sign reading's timing is
"earlier" for one taken before it was said, and left out for one taken now. The medical history
prompt's examples give every item's member, the patient's included, as the prompt asks."""
import json
from pathlib import Path

import pytest
import yaml

from llm_extraction_service import schema
from llm_extraction_service.model import QwenExtractor

PROMPTS = Path(__file__).resolve().parents[3] / "llm_extraction_service" / "prompts"


def item(**fields) -> dict:
    return {"entity": "baseline_condition", "value": "diabetes", "quotes": [{"text": "he's diabetic", "time": 1.0}], **fields}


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


def test_the_history_prompts_examples_give_every_items_member() -> None:
    prompt = QwenExtractor._load_prompts(str(PROMPTS / "separated"))["medical_history"]
    examples = [json.loads(line) for line in prompt.splitlines() if line.startswith('{"extractions"')]
    items = [it for example in examples for it in example["extractions"]]
    assert items, "the medical history prompt has no example items"
    assert [it for it in items if "member" not in it] == []
    assert {it["member"] for it in items} >= {"patient"}


def test_the_yaml_lists_exactly_the_schemas_history_kinds() -> None:
    shared = yaml.safe_load((PROMPTS / "_shared.yaml").read_text())
    assert list(shared["medical_history"]["entities"]) == list(schema.MedicalHistory.ENTITIES)


@pytest.mark.parametrize("entity", ["baseline_condition", "prior_symptom", "Prior symptom", "baseline condition"])
def test_a_baseline_condition_or_a_prior_symptom_is_a_kind(entity: str) -> None:
    items, errors = schema.validate("medical_history", [item(entity=entity)])
    assert errors == [] and items[0]["entity"] == entity.lower().replace(" ", "_")


def test_the_history_prompts_examples_leave_out_a_current_symptom() -> None:
    prompt = QwenExtractor._load_prompts(str(PROMPTS / "separated"))["medical_history"]
    examples = [json.loads(line) for line in prompt.splitlines() if line.startswith('{"extractions"')]
    items = [it for example in examples for it in example["extractions"]]
    assert {it["entity"] for it in items} >= {"baseline_condition", "prior_symptom"}
    assert "neck pain" in prompt and not [it for it in items if "neck" in it["value"]]


@pytest.mark.parametrize("said, value", [("beers", "alcohol"), ("Hennessy", "alcohol"), ("alcohol dependence", "alcohol"),
                                         ("drinking", "alcohol"), ("cigarettes", "tobacco"), ("nicotine use", "tobacco"),
                                         ("vaping", "tobacco"), ("heroin", "heroin"), ("crack", "crack"),
                                         ("alcohol and acid use", "alcohol and acid use")])
def test_a_drink_is_alcohol_and_smoking_is_tobacco(said: str, value: str) -> None:
    items, errors = schema.validate("medical_history", [item(entity="substance_use", value=said)])
    assert errors == [] and items[0]["value"] == value


def test_only_substance_use_is_named_by_its_class() -> None:
    items, errors = schema.validate("medical_history", [item(entity="medication", value="nicotine patch"),
                                                        item(entity="allergy", value="wine")])
    assert errors == [] and [it["value"] for it in items] == ["nicotine patch", "wine"]


def test_the_history_prompts_example_names_a_drink_alcohol() -> None:
    prompt = QwenExtractor._load_prompts(str(PROMPTS / "separated"))["medical_history"]
    examples = [json.loads(line) for line in prompt.splitlines() if line.startswith('{"extractions"')]
    uses = [it for example in examples for it in example["extractions"] if it["entity"] == "substance_use"]
    assert uses and {it["value"] for it in uses} == {"alcohol"}


def test_the_history_prompts_example_names_a_condition_clinically() -> None:
    prompt = QwenExtractor._load_prompts(str(PROMPTS / "separated"))["medical_history"]
    examples = [json.loads(line) for line in prompt.splitlines() if line.startswith('{"extractions"')]
    conditions = {it["value"] for example in examples for it in example["extractions"]
                  if it["entity"] == "baseline_condition"}
    assert {"hypertension", "myocardial infarction"} <= conditions
    assert not conditions & {"high blood pressure", "heart attack"}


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

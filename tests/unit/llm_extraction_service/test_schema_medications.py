"""schema: a new medication administration's entity is one of Medication.ENTITIES, the list in
prompts/_shared.yaml, which the medications prompt shows the model."""
from pathlib import Path

import pytest
import yaml

from llm_extraction_service import schema
from llm_extraction_service.model import QwenExtractor

PROMPTS = Path(__file__).resolve().parents[3] / "llm_extraction_service" / "prompts"


def given(entity):
    return schema.validate("medications", [{"action": "given", "entity": entity, "dose": 5, "quotes": [{"text": "five of it", "time": 1.0}]}])


def test_a_listed_medication_is_kept():
    items, errors = given("ketamine")
    assert errors == []
    assert items[0]["entity"] == "ketamine"


@pytest.mark.parametrize("stated, entity", [("Tranexamic acid", "tranexamic_acid"), ("Normal saline", "normal_saline"),
                                            ("Fentanyl", "fentanyl"), ("Vitamin K", "vitamin_k")])
def test_an_entity_is_normalized_to_its_listed_name(stated, entity):
    items, errors = given(stated)
    assert errors == []
    assert items[0]["entity"] == entity


def test_a_medication_not_in_the_list_is_dropped():
    items, errors = given("acetaminophen")
    assert items == []
    assert any("'acetaminophen' is not one of" in e for e in errors)


def test_an_update_needs_no_entity():
    items, errors = schema.validate("medications", [{"action": "rate_changed", "ref": "ketamine-1", "rate": 2,
                                                     "quotes": [{"text": "up to 2", "time": 1.0}]}])
    assert errors == []
    assert len(items) == 1


def test_the_yaml_lists_exactly_the_schemas_medications():
    shared = yaml.safe_load((PROMPTS / "_shared.yaml").read_text())
    assert list(shared["medications"]["entities"]) == list(schema.Medication.ENTITIES)


def test_the_medications_prompt_lists_every_medication():
    prompt = QwenExtractor._load_prompts(str(PROMPTS / "separated"))["medications"]
    for entity in schema.Medication.ENTITIES:
        assert f"\n- {entity}: " in prompt


def test_a_yaml_medication_list_that_differs_from_the_schemas_is_an_error():
    shared = yaml.safe_load((PROMPTS / "_shared.yaml").read_text())
    shared["medications"]["entities"]["aspirin"] = "a medication"
    with pytest.raises(ValueError, match="medications.entities"):
        QwenExtractor._prompt_fragments(shared)


def test_each_administration_event_keeps_its_own_quotes():
    records = [{"segment": 1, "extractions": [{"action": "started", "id": "norepinephrine-1", "entity": "norepinephrine", "rate": 5,
                                               "quotes": [{"text": "start the norad at 5", "time": 10.0}]}]},
               {"segment": 2, "extractions": [{"action": "rate_changed", "ref": "norepinephrine-1", "rate": 8,
                                               "quotes": [{"text": "up to 8", "time": 30.0}, {"text": "norad at 8", "time": 32.0}]}]}]
    [admin] = schema.merge_medications(records)
    assert "quotes" not in admin
    assert [(e["segment"], e["action"], e["time"], [q["text"] for q in e["quotes"]]) for e in admin["events"]] == [
        (1, "started", 10.0, ["start the norad at 5"]), (2, "rate_changed", 30.0, ["up to 8", "norad at 8"])]
    assert admin["rate"] == 8 and admin["status"] == "running"

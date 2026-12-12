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


@pytest.mark.parametrize("stated, entity", [("Tranexamic acid", "tranexamic_acid"), ("Normal saline solution", "normal_saline_solution"),
                                            ("Fentanyl", "fentanyl"), ("succinyl-choline", "succinyl_choline")])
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

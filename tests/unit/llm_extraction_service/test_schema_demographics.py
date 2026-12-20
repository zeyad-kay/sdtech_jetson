"""schema.merge_demographics: each demographic's value is the one most of the segments that state it
give (a tie going to the latest), with how much they agree and the values they disagree on."""
from llm_extraction_service import schema


def record(segment: int, *items: dict) -> dict:
    return {"segment": segment, "extractions": list(items)}


def item(entity: str, value, unit=None, quote: str = "q") -> dict:
    it = {"entity": entity, "value": value, "quotes": [{"text": f"{quote}{value}", "time": 1.0}]}
    return {**it, "unit": unit} if unit is not None else it


def merged(records: list[dict]) -> dict[str, dict]:
    return {m["entity"]: m for m in schema.merge_demographics(records)}


def test_nothing_stated_gives_nothing() -> None:
    assert schema.merge_demographics([]) == []
    assert schema.merge_demographics([record(1)]) == []


def test_the_value_most_segments_state_wins_over_the_latest() -> None:
    sex = merged([record(1, item("sex", "female")), record(2, item("sex", "female")),
                  record(3, item("sex", "male")), record(4, item("sex", "female")),
                  record(5, item("sex", "male"))])["sex"]
    assert sex["value"] == "female"
    assert (sex["support"], sex["total"], sex["agreement"]) == (3, 5, 0.6)
    assert sex["segments"] == [1, 2, 4]
    assert [q["text"] for q in sex["quotes"]] == ["qfemale"] * 3
    assert sex["alternatives"] == [{"value": "male", "unit": None, "support": 2, "segments": [3, 5]}]


def test_a_tie_goes_to_the_value_stated_last() -> None:
    age = merged([record(1, item("age", 44, "years")), record(2, item("age", 45, "years"))])["age"]
    assert age["value"] == 45 and age["agreement"] == 0.5
    assert age["alternatives"][0]["value"] == 44


def test_full_agreement_has_no_alternatives() -> None:
    sex = merged([record(s, item("sex", "male")) for s in (1, 4, 9)])["sex"]
    assert (sex["value"], sex["support"], sex["total"], sex["agreement"]) == ("male", 3, 3, 1.0)
    assert sex["alternatives"] == []


def test_a_unitless_statement_counts_for_the_same_number_with_a_unit() -> None:
    weight = merged([record(1, item("weight", 70)), record(2, item("weight", 70, "kg")),
                     record(3, item("weight", 70, "lb")), record(4, item("weight", 70, "KG"))])["weight"]
    assert (weight["value"], weight["unit"], weight["support"], weight["total"]) == (70, "kg", 3, 4)
    assert weight["alternatives"] == [{"value": 70, "unit": "lb", "support": 1, "segments": [3]}]


def test_age_without_a_unit_is_in_years() -> None:
    age = merged([record(1, item("age", 22)), record(2, item("age", 22, "years"))])["age"]
    assert (age["unit"], age["support"]) == ("years", 2)


def test_demographics_come_in_field_order_each_counted_on_its_own() -> None:
    out = schema.merge_demographics([record(1, item("weight", 80, "kg"), item("sex", "male")),
                                     record(2, item("age", 50, "years"), item("sex", "male"))])
    assert [m["entity"] for m in out] == ["age", "sex", "weight"]
    assert [m["total"] for m in out] == [1, 2, 1]


def test_other_spellings_of_a_unit_are_one_unit() -> None:
    weight = merged([record(1, item("weight", 400, "lb")), record(2, item("weight", 400, "lbs")),
                     record(3, item("weight", 400, "Pounds"))])["weight"]
    assert (weight["unit"], weight["support"], weight["alternatives"]) == ("lb", 3, [])

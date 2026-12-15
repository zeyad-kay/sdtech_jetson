"""schema.merge_mechanism: the mechanism of injury as a whole: the entity and the cause most of the
segments that state it give (a tie going to the latest), and the latest details."""
from llm_extraction_service import schema


def record(segment: int, entity: str, cause: str, details: str | None = None) -> dict:
    it = {"entity": entity, "cause": cause, "quotes": [{"text": f"{cause} {segment}", "time": float(segment)}]}
    return {"segment": segment, "extractions": [{**it, "details": details} if details else it]}


def test_nothing_stated_gives_an_empty_mechanism() -> None:
    assert schema.merge_mechanism([]) == {}


def test_the_cause_most_segments_give_wins_and_the_latest_details_are_kept() -> None:
    m = schema.merge_mechanism([record(1, "blunt", "fall", "from a ladder"), record(3, "blunt", "assault"),
                                record(5, "blunt", "fall", "from a ladder of about 3 m")])
    assert (m["entity"], m["cause"], m["details"]) == ("blunt", "fall", "from a ladder of about 3 m")
    assert (m["support"], m["total"], m["agreement"], m["segments"]) == (2, 3, 0.67, [1, 5])
    assert [q["text"] for q in m["quotes"]] == ["fall 1", "fall 5"]
    assert m["alternatives"] == [{"cause": "assault", "support": 1, "segments": [3]}]


def test_the_entity_is_voted_on_its_own_and_a_tie_goes_to_the_latest() -> None:
    m = schema.merge_mechanism([record(1, "blunt", "assault"), record(2, "penetrating", "stabbing")])
    assert (m["entity"], m["cause"], m["agreement"]) == ("penetrating", "stabbing", 0.5)

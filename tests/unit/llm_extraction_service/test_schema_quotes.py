"""schema: a quote in the model's reply is looked up in the transcript and timed from it, even
when the reply gives a time; a saved record's quotes keep their times."""
from common.utils import quote_time, word_tokens
from llm_extraction_service import schema

TEXT = "He fell off a ladder about three metres and landed flat on his back."
WORDS = [{"word": w, "start": 100.0 + i} for i, w in enumerate(TEXT.split())]
TOKENS = word_tokens(WORDS)


def time_of(text):
    return quote_time(text, TOKENS, WORDS)


def check(quote):
    return schema.validate("mechanism_of_injury", [{"entity": "blunt", "value": "fall", "quotes": [quote]}], time_of)


def test_a_quoted_string_is_timed_from_the_transcript():
    items, errors = check("fell off a ladder")
    assert errors == []
    assert items[0]["quotes"] == [{"text": "fell off a ladder", "time": 101.0}]


def test_a_time_the_model_gives_is_replaced_by_the_transcripts():
    items, errors = check({"text": "fell off a ladder", "time": 5.0})
    assert errors == []
    assert items[0]["quotes"] == [{"text": "fell off a ladder", "time": 101.0}]


def test_a_quote_with_a_time_is_still_dropped_when_it_is_not_in_the_transcript():
    items, errors = check({"text": "fell off a roof", "time": 5.0})
    assert items == []
    assert any("not found in the transcript" in e for e in errors)


def test_a_saved_record_keeps_its_quote_times():
    record = [{"entity": "blunt", "value": "fall", "quotes": [{"text": "fell off a roof", "time": 5.0}]}]
    items, errors = schema.validate("mechanism_of_injury", record)
    assert errors == []
    assert items[0]["quotes"] == [{"text": "fell off a roof", "time": 5.0}]

"""common.utils.quote_time: a quote is found only when it is in the words word for word."""
import pytest

from common.utils import quote_time, word_tokens

TEXT = "He fell off a ladder about three metres and landed flat on his back. Give him fifty of fentanyl IV. BP's 120 over 80."
WORDS = [{"word": w, "start": float(i)} for i, w in enumerate(TEXT.split())]
TOKENS = word_tokens(WORDS)


def find(quote: str):
    return quote_time(quote, TOKENS, WORDS)


@pytest.mark.parametrize("quote, start", [
    ("He fell off a ladder about three metres and landed flat on his back.", 0.0),  # all of a sentence
    ("fell off a ladder", 1.0),                       # part of one
    ("Fell off a ladder.", 1.0),                      # case and punctuation don't count
    ("his back. Give him fifty", 12.0),               # across a sentence end
    ("BP's 120 over 80", 20.0),                       # a word split by normalizing ("bp s")
    ("bp s 120 over 80", 20.0),
])
def test_a_quote_in_the_words_is_found_at_its_first_word(quote, start):
    assert find(quote) == start


@pytest.mark.parametrize("quote", [
    "fell from a ladder of three metres",             # paraphrased
    "Give him fifty of morphine IV",                  # a word changed
    "He fell off a roof",
    "Give him 50 of fentanyl IV",                     # a number written differently
    "fell off ladder",                                # a word left out
    "fell off a tall ladder",                         # a word added
    "landed on his back after he fell off a ladder",  # reordered
    "He fell off a ladder. BP's 120 over 80.",        # joined from two places
    "He fell off a ladder about three metres and landed flat on his back yesterday",  # runs past the words
    "",
    "...",
])
def test_a_quote_not_in_the_words_word_for_word_is_not_found(quote):
    assert find(quote) is None


def test_a_repeated_quote_is_found_at_its_first_occurrence():
    words = [{"word": w, "start": float(i)} for i, w in enumerate("pain in the neck and pain in the back".split())]
    assert quote_time("pain in the", word_tokens(words), words) == 0.0


def test_no_words_finds_nothing():
    assert quote_time("anything", [], []) is None

from dataclasses import replace

from avito_qa.bid_signals import bids
from avito_qa.dataset import Chat, Message
from avito_qa.policy import rescue


def chat(*buyer, seller="", category="Goods"):
    return Chat(
        "ignored", category, [Message(True, seller), *(Message(False, b) for b in buyer)], None
    )


def test_span_is_original_only():
    c = chat("Добрый день! Если за 3 500 руб договоримся?")
    (hit,) = bids(c)
    assert hit.text == "3 500 руб"
    assert hit.text == c.messages[hit.turn].text[hit.start : hit.end]
    assert not c.messages[hit.turn].seller
    assert not bids(chat("Хорошо", seller="За 3 500 руб договоримся?"))


def test_unit_and_mask_excluded():
    assert not bids(chat("На 12 часов договоримся?"))
    assert not bids(chat("За <PHONE-#0> договоримся?"))


def test_preserve_nonempty_and_reject_conflicts():
    no = {"NONE": 0.6, "35": 0.4}
    yes = {"NONE": 0.1, "35": 0.9}
    c = chat("За 35 договоримся?", category="Services")
    assert rescue(c, yes, no, no, "NONE", no, no, 900) == ("35", "original")
    assert rescue(c, no, no, no, "NONE", yes, no, 900)[0] == "NONE"
    assert rescue(c, no, yes, no, "35", None, None, 100)[0] == "35"
    dual = chat("За 35 договоримся?", "За 45 договоримся?")
    assert rescue(dual, no, yes, no, "35", None, None, 100)[0] == "NONE"
    assert rescue(
        replace(c, chat_id="changed", target="random"), no, yes, no, "35", None, None, 100
    ) == rescue(c, no, yes, no, "35", None, None, 100)


def test_long_dialogue_requires_second_vote():
    no = {"NONE": 0.6, "42": 0.4}
    yes = {"NONE": 0.1, "42": 0.9}
    row = chat("42")
    assert rescue(row, no, no, no, "42", yes, None, 768)[0] == "NONE"
    assert rescue(row, no, no, no, "42", yes, None, 769) == ("42", "long")
    assert rescue(row, no, no, no, "NONE", yes, None, 1000)[0] == "NONE"

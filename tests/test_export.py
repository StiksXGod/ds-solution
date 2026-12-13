import csv
import json

import pytest

from avito_qa.dataset import Chat, Message
from avito_qa.ensemble import mix, replay
from avito_qa.extractive_f1 import counts
from avito_qa.predict import validate
from avito_qa.storage import file_hash, write


def test_replay_preserves_offsets_none_and_test_order(tmp_path):
    test = tmp_path / "test.csv"
    text = "Заберу за 3 500 руб."
    with test.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["chat_id", "vertical", "payload"])
        writer.writerow(["second", "Goods", json.dumps([{"side": False, "text": text}])])
        writer.writerow(["first", "Services", json.dumps([{"side": True, "text": "Цена 350"}])])
    price = "3 500 руб"
    model = {"NONE": 0.1, price: 0.9}
    empty = {"NONE": 1.0}
    bank = tmp_path / "scores.json.gz"
    rows = [
        {
            "chat_id": key,
            "4b": p,
            "8b": p,
            "tokens": 0,
            "context": None,
            "focus": None,
            "bert": "NONE",
        }
        for key, p in (("second", model), ("first", empty))
    ]
    write(bank, {"version": 1, "sha256": file_hash(test), "rows": rows})
    out = tmp_path / "answer.csv"
    info = replay(test, bank, out)
    assert info["prices"] == 1
    assert out.read_text() == "chat_id,target_price\nsecond,3 500 руб\nfirst,NONE\n"

    rows.reverse()
    write(bank, {"version": 1, "sha256": file_hash(test), "rows": rows})
    with pytest.raises(ValueError, match="different test order"):
        replay(test, bank, out)


def test_validate_rejects_seller_price_and_duplicate_ids(tmp_path):
    file = tmp_path / "answer.csv"
    chat = Chat("example", "Goods", (Message(True, "Цена 40"), Message(False, "Цена 35")))
    file.write_text("chat_id,target_price\nexample,40\n")
    with pytest.raises(ValueError, match="non-extractive"):
        validate(file, [chat])

    file.write_text("chat_id,target_price\nexample,35\nexample,NONE\n")
    with pytest.raises(ValueError, match="duplicate"):
        validate(file, [chat, chat])


def test_mix_and_exact_f1():
    p, q = {"NONE": 0.8, "19": 0.2}, {"19": 0.8, "NONE": 0.2}
    assert mix([p, q]) == pytest.approx({"NONE": 0.5, "19": 0.5})
    targets = [Chat(str(i), "Goods", (), x) for i, x in enumerate(["19", "NONE", "30"])]
    result = counts(targets, ["19", "NONE", "31"])["Goods"]
    assert (result.gold, result.predicted, result.exact_prices, result.f1) == (2, 2, 1, 0.5)

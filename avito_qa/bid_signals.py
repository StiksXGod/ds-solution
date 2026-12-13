"""Conservative evidence for buyer bids in Russian. Every hit has original message offsets."""

import re
from dataclasses import dataclass

from .candidates import spans
from .normalization import CURRENCY, MILLION, THOUSAND

# Match a whole price atom. Don't let a year, item count or installment start a bid.
amount = re.compile(
    rf"(?<![\w#])\d+(?:(?:[ \u00a0\u202f]+\d{{3}}\b)+|(?:[,.]\d+)+)?"
    rf"(?:\s*(?:{MILLION}|{THOUSAND})(?![а-яa-zё]))?(?:\s*\.?\s*(?:{CURRENCY})(?![а-яa-zё]))?(?!\w)",
    re.I,
)
skip_units = re.compile(
    r"^\s*(?:год\w*|лет|мес\w*|мин\w*|дн\w*|час\w*|недел\w*|м2|км|шт\w*|га|кв\w*|раз\w*|сот\w*|чел\w*|сут\w*|%)(?!\w)",
    re.I,
)
seller_ask = re.compile(
    r"сколько (?:вы )?(?:предлож|да(дите|шь)|готовы|сейчас есть)|ваш[ауе]? (?:сумм|цен|бюджет|предлож)|какую сумм|какая (?:ваша )?цена|по чем хотите|на какую сумму|рассчитываете",
    re.I,
)
greeting = re.compile(r"^(?:здра\w+|привет|добр\w+ (?:день|утро|вечер))[\s!,.]*$", re.I)


@dataclass(frozen=True)
class Hit:
    cue: str
    text: str
    turn: int
    start: int
    end: int


def signal(left, right, chat, index, value, previous):
    prefix = left.rstrip()
    tail = right.strip(" \t.,!?):;\n")
    close = re.search(r"(?:^|\W)(за|по|на)$", prefix)
    if close and re.match(r"^(?:не\s*)?договорим", tail):
        return "negotiate"
    if close and re.match(r"^(?:[а-яё]+\s+){0,3}рассмотр", tail):
        return "consider"
    if close and re.match(
        r"^(?:не\s+)?(?:продадите|продашь|отдадите|отдашь|уступите|заберу|возьму|сдадите|сниму|поедете|сделаете|куплю|отпустите)",
        tail,
    ):
        return "agreement"
    if re.search(
        r"\b(?:предлагаю|могу предложить|мой бюджет|готов[аы]? (?:заплатить|дать|предложить)|моя цена|даю)(?: за)?[ .,:-]*$",
        prefix,
    ):
        return "offer"
    if re.search(
        r"\b(?:торг\w*|скин[еу]\w*|уступ\w*|сни[зж]\w*|сброс\w*)[^\d!?]{0,14}\bдо$", prefix
    ):
        return "bargain"
    if close and re.search(
        r"\b(?:сниму|возьму|заберу|куплю|арендую|готова? купить|могу купить|готова? забрать|хочу купить|готова? взять)\b[^.?!\d]{0,85}\bза$",
        prefix,
    ):
        return "buy"
    if close and re.search(
        r"\b(?:можно(?: ли)?|хочу|могу|готов[аы]?) (?:у вас )?(?:купить|взять|снять|забрать)\b[^.?!]{0,60}\bза$",
        prefix,
    ):
        return "buy"
    if re.search(
        r"\b(?:на руках|в кармане)\s*(?:есть|только|имеется|сейчас|ровно)?[ .,:-]*$", prefix
    ) or re.match(r"^(?:у меня )?(?:есть )?на руках\b", tail):
        return "cash"
    if re.search(r"\bза$", prefix) and re.match(
        r"^(?:не )?(?:получится|вариант|реально|никак)\b", tail
    ):
        return "negotiate_question"
    if (
        re.search(r"\b(?:максимум|потолок|бюджет|могу дать)\s*(?:до|у меня)?[ .,:-]*$", prefix)
        and previous
    ):
        return "limit_repeat"
    if not tail and re.search(r"(?:^|\s)(?:тысяч[иуа]?|тыщ[иуа]?) за$", prefix):
        return "approx"
    if chat.vertical in ("Transport", "Goods", "Realty"):
        if (
            not tail
            and re.fullmatch(r"(?:у меня )?есть", prefix)
            or re.search(r"\bинтересно\s*\d+[–—-]$", prefix)
            or not prefix
            and not tail
        ) and any(
            m.seller and seller_ask.search(m.text) for m in chat.messages[max(0, index - 9) : index]
        ):
            return "reply"
        if (
            chat.vertical == "Transport"
            and index == 0
            and greeting.fullmatch(left)
            and not tail
            and value.isdigit()
            and len(value) >= 3
        ):
            return "short"
    return ""


def bids(c):
    seen = set()
    offers = []
    for j, text in c.buyers:
        if not re.search(r"\d", text):
            continue
        low = text.lower().replace("ё", "е")
        for m in amount.finditer(text):
            val = m[0]
            l, r = low[: m.start()], low[m.end() :]
            if (
                skip_units.match(r)
                or re.search(r"[\d.,]\d[,.]$", l)
                or re.match(r"^\s*[-–—]\s*\d", r)
            ):
                continue
            if re.search(r"(?:\b(?:год|скидк\w*|залог|предоплат\w*)\s*(?:в )?|[+#])$", l.rstrip()):
                continue
            cue = signal(l, r, c, j, val, val in seen)
            seen.add(val)
            if not cue:
                continue
            # Keep only candidate boundaries the original ranker can actually express.
            if (m.start(), m.end()) not in spans(text):
                continue
            if re.match(r"^\s*(?:\+|плюс\b)", r):
                continue
            offers.append(Hit(cue, val, j, m.start(), m.end()))
    return offers

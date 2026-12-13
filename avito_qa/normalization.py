"""Interpret numeric expressions for features only. Offsets belong to the generator."""

import re
from dataclasses import dataclass
from itertools import product

HSPACE = r"[^\S\r\n\v\f]"
SPACE = HSPACE + "*"
THOUSAND = r"(?:тысяч(?:ами|ах|ей|ью|и|а|у)?|тыш(?:ач)?|тыщ(?:ами|ей|и|а|у)?|тыс(?:с|ч)?|тысяче|тыче|тыч|тым|тыр|тсч|тис(?:ич)?|тисяч|ты|тч|т\.?[^\S\r\n]*[рp]|тр|т|к|k|косар(?:ей|я|ь)|штук[аи]?)"
MILLION = r"(?:миллион(?:ами|ов|ах|а|у)?|мильон(?:ов|а)?|милион(?:а|ов)?|миллионн|миль|милл?|млнн?|мл|лям(?:ов|а|у|он)?|лимон(?:ов|а)?|кк|м[.]л|м)"
CURRENCY = r"(?:рубл(?:ями|ей|я|ь|ю)|руб|ру[бп]л?\.?|[рp]|рэ|рубле|рубль|дирхам(?:ов)?|₽|€|\$|доллар(?:ов|а)?|евро|у\.?[ ]?е\.?)"

NUMBER_WORDS = {
    "ноль": 0,
    "один": 1,
    "одна": 1,
    "одну": 1,
    "два": 2,
    "две": 2,
    "двух": 2,
    "три": 3,
    "трех": 3,
    "четыре": 4,
    "пять": 5,
    "шесть": 6,
    "семь": 7,
    "восемь": 8,
    "девять": 9,
    "десять": 10,
    "одиннадцать": 11,
    "двенадцать": 12,
    "тринадцать": 13,
    "четырнадцать": 14,
    "пятнадцать": 15,
    "шестнадцать": 16,
    "семнадцать": 17,
    "восемнадцать": 18,
    "девятнадцать": 19,
    "двадцать": 20,
    "тридцать": 30,
    "сорок": 40,
    "пятьдесят": 50,
    "шестьдесят": 60,
    "семьдесят": 70,
    "восемьдесят": 80,
    "девяносто": 90,
    "сто": 100,
    "двести": 200,
    "триста": 300,
    "четыреста": 400,
    "пятьсот": 500,
    "шестьсот": 600,
    "семьсот": 700,
    "восемьсот": 800,
    "девятьсот": 900,
    "полтора": 1.5,
    "полторы": 1.5,
    "сотка": 100,
    "сотку": 100,
    "соточку": 100,
    "полтинник": 50,
    "десятку": 10,
    "пятерку": 5,
    "единичку": 1,
    "трехсот": 300,
    "пятьсят": 50,
    "двестиписят": 250,
    "пару": 2,
    "полляма": 500000,
    "полмиллиона": 500000,
    "полтысячи": 500,
}
WORD_ATOM = (
    "(?:"
    + "|".join(sorted(NUMBER_WORDS, key=len, reverse=True))
    .replace("трех", "тр[её]х")
    .replace("пятерку", "пят[её]рку")
    + ")"
)
DIGITS = rf"\d+(?:(?:{SPACE}[.,]{SPACE}|{HSPACE}+)\d{{3}}(?!\d))*(?:{SPACE}[.,]{SPACE}\d+)?"
PARTS = re.compile(rf"{DIGITS}|\d+(?:[:'’]\d{{3}})+|[а-яёa-z]+|[₽€$]", re.I)
SCALE_K = re.compile(THOUSAND, re.I)
SCALE_M = re.compile(MILLION, re.I)
MONEY = re.compile(CURRENCY, re.I)
THOUSAND_RUB = re.compile(r"(?<![а-яa-z])т[.]?[^\S\r\n]*[рp][.]?(?![а-яa-z])", re.I)
RANGE_SEPARATOR = re.compile(r"(?<=\d)[^\S\r\n]*(?:[-–—]|до|или)[^\S\r\n]*(?=\d)", re.I)


@dataclass(frozen=True, slots=True)
class Amount:
    value: float
    interpretations: tuple[float, ...]
    scale: int
    currency: bool
    explicit: bool


def digit_values(text):
    clean = re.sub(r"[\s'’:]", "", text)
    parts = re.split("[.,]", clean)

    def number(value):
        return min(float(value), 1e30)

    if len(parts) == 1:
        return (number(parts[0]),)
    grouped = all(len(part) == 3 for part in parts[1:])
    decimal = number("".join(parts[:-1]) + "." + parts[-1])
    if grouped:
        integer = number("".join(parts))
        return tuple(dict.fromkeys((integer, decimal))) if len(parts) == 2 else (integer,)
    return (decimal,)


def combine(left, right, multiplier=1):
    return tuple(dict.fromkeys(a + b * multiplier for a, b in product(left, right)))[:16]


def parse(text, inherited_scale=1):
    text = text.lower().replace("ё", "е")
    prices = RANGE_SEPARATOR.split(text, maxsplit=1)
    if len(prices) == 2:
        return parse(prices[-1], inherited_scale)
    text = re.sub(r"(?<=\d)[:'’](?=\d{3}(?!\d))", "", text)
    text = re.sub(r"м\.л\b", "млн", text)
    text, short = THOUSAND_RUB.subn("т руб", text)
    segments = []
    current = (0.0,)
    has_number = False
    currency = bool(short)
    scale = 1
    for part in PARTS.findall(text):
        if part[0].isdigit():
            current = combine(current, digit_values(part))
            has_number = True
        elif part in NUMBER_WORDS or part == "половиной":
            current = combine(current, (NUMBER_WORDS.get(part, 0.5),))
            has_number = True
        elif SCALE_M.fullmatch(part) or SCALE_K.fullmatch(part):
            multiplier = 1000000 if SCALE_M.fullmatch(part) else 1000
            segments.append((current if has_number else None, multiplier))
            scale = max(multiplier, scale)
            current, has_number = (0.0,), False
        elif MONEY.fullmatch(part):
            currency = True

    if len(segments) == 1 and segments[0][0] is None and has_number and scale == 1000:
        values = tuple(v * scale for v in current)
    else:
        values = (0.0,)
        for group, multiplier in segments:
            values = combine(values, group if group is not None else (1.0,), multiplier)
        literal = combine(values, current)
        if scale == 1000000 and has_number and 0 < current[0] < 1000:
            values = combine(values, current, 1000) + literal
        else:
            values = literal

    if scale == 1 and not currency:
        preferred = inherited_scale if inherited_scale > 1 else 1
        values = (
            tuple(v * preferred for v in values)
            + values
            + (tuple(v * 1000 for v in values if 0 < v < 10000))
            + (tuple(v * 1000000 for v in values if 0 < v < 100))
        )
    values = tuple(dict.fromkeys(values))
    return Amount(values[0], values, scale, currency, bool(scale > 1 or currency))

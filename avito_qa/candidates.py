"""Generate buyer-only alternatives with exact original character offsets."""

import re
from dataclasses import dataclass

from .normalization import CURRENCY, HSPACE, MILLION, SPACE, THOUSAND, WORD_ATOM, parse

DIGIT = re.compile(r"\d+")
NUMBER = re.compile(
    rf"\d+(?:(?:{SPACE}[.,:'’]{SPACE}|{HSPACE}+)\d{{3}}(?!\d))*(?:{SPACE}[.,]{SPACE}\d+)?"
)
WORD = re.compile(
    rf"(?<![\w])(?:{WORD_ATOM}|миллион(?:а|ов)?|мильон|лям(?:а|ов|он)?|лимон|мил|милион|тыс|тысяч[ауи]?|тыщ[ауи]?|косарь)(?![\w])",
    re.I,
)
JOIN_WORDS = re.compile(rf"{HSPACE}+(?:с{HSPACE}+половиной|{WORD_ATOM})(?!\w)", re.I)
SCALE = re.compile(rf"{SPACE}(?:{MILLION}|{THOUSAND})(?![а-яёa-z])", re.I)
CASH = re.compile(rf"{SPACE}{CURRENCY}(?:(?<=₽)|(?<=€)|(?<=\$)|(?![а-яёa-z]))", re.I)
MIXED = re.compile(rf"{HSPACE}+\d{{1,3}}(?!\d)", re.I)
LEADING = re.compile(r"[$€₽][^\S\r\n]*$")
RANGE = re.compile(r"^\s*(?:[-–—/]|до|или)\s*$", re.I)
RANGE_SCAN = re.compile(
    rf"\d+(?:[.,]\d+)?{SPACE}(?:{MILLION}|{THOUSAND})?{SPACE}([-–—/]|до\b|или\b){SPACE}\d", re.I
)
PUNCT_SCALE = re.compile(rf"{SPACE}[.,]{SPACE}(?:{MILLION}|{THOUSAND})(?![а-яёa-z])", re.I)
COMPOUND = re.compile(rf"{SPACE}\d{{1,4}}(?:[.,]\d{{3}})?(?!\d)")
PREFIX_SCALE = re.compile(
    rf"(?<!\w)(?:тыс(?:яч)?|мил(?:лион)?|лям|рубля|млн){HSPACE}+(?:за{HSPACE}+)?$", re.I
)
EXTENSION = re.compile(
    rf"(?:{SPACE}(?:нал(?:ичные|ом)?|потолок|максимум|ежемесячн\w*|[лoо]|лур|ток|креди|рт|ҳазор|десятка|сот|ООО рублей)(?!\w)"
    rf"|{SPACE}(?:/|[вс]{HSPACE}+|за{HSPACE}+|[.+]{SPACE}){SPACE}(?:месяц|мес|сутки|час|кг|куб|ку|квадрат|к?коммуналк\w*|счетчики|человека|ндс|м2|1 кв\. м)(?!\w)"
    rf"|{SPACE}(?:\+\-|@|-ку))",
    re.I,
)
LOOSE_NUMBER = re.compile(rf"\d{{1,4}}{HSPACE}+\d{{1,2}}(?!\d)")
STANDALONE = re.compile(r"(?<!\w)(?:пол цены|лям чик)(?!\w)", re.I)
MASKED = re.compile(r"<[^<>\n]*#\d+>|\\u[0-9a-f]{4}", re.I)
GLUED = re.compile(r"^(?:ты[шсщ]|т[рp]|млн|мил|руб|р[уь])", re.I)


@dataclass(frozen=True, slots=True)
class Candidate:
    candidate_id: str
    chat_id: str
    vertical: str
    message_id: int
    start_char: int
    end_char: int
    raw_text: str
    normalized_value: float
    interpretations: tuple[float, ...]
    scale: int
    currency: bool
    local_context: str
    position: float
    range_role: int = 0

    @property
    def is_none(self):
        return self.message_id == -1


def spans(text, include_words=True):
    """Emit maximal expressions and plausible annotation boundary variants."""
    masked = {i for m in MASKED.finditer(text) for i in range(*m.span())}
    edges = set()

    def add(start, end):
        if end > start and not any(i in masked for i in range(start, end)):
            edges.add((start, end))
            if (
                end < len(text)
                and text[end] == "."
                and (text[end - 1].isalpha() or "." in text[start:end])
            ):
                edges.add((start, end + 1))

    def suffixes(start, end):
        add(start, end)
        decimal_prefix = LEADING.search(text[:start])
        if decimal_prefix:
            add(decimal_prefix.start(), end)
        scale = SCALE.match(text, end) or PUNCT_SCALE.match(text, end)
        prefix_scale = PREFIX_SCALE.search(text[:start])
        if prefix_scale:
            add(prefix_scale.start(), end)
        if re.match(r"[лЛ]", text[end:]) and (following := MIXED.match(text, end + 1)):
            second_scale = SCALE.match(text, following.end())
            if second_scale:
                add(start, second_scale.end())
        for edge in (end, end + 1) if text[end : end + 1] == "." else (end,):
            if cash := CASH.match(text, edge):
                add(start, cash.end())
        for edge in (end, scale.end()) if scale else (end,):
            add(start, edge)
            if ext := EXTENSION.match(text, edge):
                add(start, ext.end())
            cash = CASH.match(text, edge)
            if cash:
                add(start, cash.end())
                if ext := EXTENSION.match(text, cash.end()):
                    add(start, ext.end())
                if text[cash.end() : cash.end() + 1] == "." and (
                    ext := EXTENSION.match(text, cash.end() + 1)
                ):
                    add(start, ext.end())
            if edge < len(text) and text[edge] == "." and edge > end:
                cash = CASH.match(text, edge + 1)
                if cash:
                    add(start, cash.end())
        if scale:
            following = COMPOUND.match(text, scale.end())
            if following and parse(text[start : scale.end()]).scale == 1000000:
                add(start, following.end())
                second_scale = SCALE.match(text, following.end())
                if second_scale:
                    add(start, second_scale.end())
                for boundary in (
                    (following.end(), second_scale.end()) if second_scale else (following.end(),)
                ):
                    currency_edge = boundary + int(text[boundary : boundary + 1] == ".")
                    if cash := CASH.match(text, currency_edge):
                        add(start, cash.end())
        elif GLUED.match(text[end : end + 15]) and text[end : end + 1].isalpha():
            tail = re.match(r"[а-яёa-z]{2,12}", text[end:], re.I)
            if tail:
                add(start, end + tail.end())

    for atom in DIGIT.finditer(text):
        if atom.start() in masked:
            continue
        suffixes(*atom.span())
        if loose := LOOSE_NUMBER.match(text, atom.start()):
            suffixes(*loose.span())
        number = NUMBER.match(text, atom.start())
        if number.end() != atom.end():
            suffixes(*number.span())
            for group in re.finditer(r"\d+", number.group()):
                if group.end() < len(number.group()) and group.end() != len(atom.group()):
                    suffixes(atom.start(), atom.start() + group.end())
    if include_words:
        for match in STANDALONE.finditer(text):
            add(*match.span())
        for word in WORD.finditer(text):
            start, end = word.span()
            suffixes(start, end)
            for _ in range(3):
                follow = JOIN_WORDS.match(text, end)
                if not follow:
                    break
                end = follow.end()
                suffixes(start, end)
            if re.search(MILLION, text[start:end], re.I):
                if following := COMPOUND.match(text, end):
                    suffixes(start, following.end())
                for edge in (end, end + 1) if text[end : end + 1] == "." else (end,):
                    if cash := CASH.match(text, edge):
                        add(start, cash.end())
    for match in RANGE_SCAN.finditer(text):
        start, end = match.span()
        final = NUMBER.match(text, end - 1)
        if final:
            suffixes(start, final.end())
    return sorted(edges)


def make_candidate(chat, message_id, start, end, extra_spans=()):
    text = chat.messages[message_id].text
    raw = text[start:end]
    base = parse(raw)
    role = 2 if RANGE_SCAN.search(raw) else 0
    inherited = 1
    for left, right in extra_spans:
        if right <= start and RANGE.fullmatch(text[right:start]):
            role = 1
        if left >= end and RANGE.fullmatch(text[end:left]):
            following = parse(text[left:right])
            inherited = max(inherited, following.scale)
            role = -1
    amount = parse(raw, inherited) if inherited > 1 and not base.explicit else base
    return Candidate(
        f"{chat.chat_id}:{message_id}:{start}:{end}",
        chat.chat_id,
        chat.vertical,
        message_id,
        start,
        end,
        raw,
        amount.value,
        amount.interpretations,
        amount.scale,
        amount.currency,
        text[max(0, start - 100) : end + 100],
        message_id / max(len(chat.messages) - 1, 1),
        role,
    )


def generate(chat):
    result = [
        Candidate(
            f"{chat.chat_id}:NONE",
            chat.chat_id,
            chat.vertical,
            -1,
            -1,
            -1,
            "NONE",
            0,
            (),
            1,
            False,
            "",
            -1,
        )
    ]
    for message_id, text in chat.buyers:
        if not text:
            continue
        edges = spans(text)
        for start, end in edges:
            result.append(make_candidate(chat, message_id, start, end, edges))
    return result

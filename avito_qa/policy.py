"""Conservative alternative for an already submitted 4B+8B ensemble.

The original extractor keeps ownership of all nonempty predictions. Two independent
checks apply only to abstentions. Inputs to the decision are model streams and the
dialogue, never a row identifier, gold label, leaderboard score or fold number.
"""

from .bid_signals import bids


def top(scores):
    return max(scores, key=scores.get)


def rescue(chat, original, small, large, bert, extended, focused, n_tokens):
    if top(original) != "NONE":
        return top(original), "original"
    # Restore a proposal whose evidence could have been removed from the prefix.
    if n_tokens > 768 and extended:
        extra = top(extended)
        if extra != "NONE" and extended[extra] >= 0.45 and extra in (bert, top(small), top(large)):
            return extra, "long"
    # Require exactly one literal quoted price after a direct purchase/negotiation cue.
    hits = bids(chat)
    if len({h.text for h in hits}) != 1:
        return "NONE", "original"
    hit = hits[-1]
    proposal = hit.text
    if hit.cue in ("short", "approx", "limit_repeat"):
        return "NONE", "original"
    # A proposal for a service can also be the supplier's own offer to sell.
    if chat.vertical == "Services" and hit.cue not in ("negotiate", "buy", "agreement"):
        return "NONE", "original"
    family = proposal in (top(small), top(large))
    window = bool(focused and top(focused) == proposal and focused[proposal] >= 0.7)
    support = proposal == bert
    # Guard against a clipped or unrelated number. Don't count two prompt variants alone.
    if (family and (support or window)) or (
        support and window and original.get(proposal, 0.0) >= 0.1
    ):
        return proposal, "cue_" + hit.cue
    return "NONE", "original"

"""Check which claims in an AI answer are backed by a reference document.

Deterministic, standard library only. The approach:

1. Split the answer into claims (one per sentence) and the reference into sentences.
2. For each claim, find the reference sentence that covers the most of its words.
   Words are weighted by rarity in the reference (IDF), so a claim that only
   shares common words like "return" with the policy does not look supported,
   and words the policy never uses count the most.
3. Look for two kinds of conflict with that best sentence: a negation that one
   side has and the other doesn't, and numbers that differ.
4. Turn the scores into a verdict per claim.

Usage:
    python3 checker.py REFERENCE_FILE ANSWER_TEXT_OR_FILE [--require FACT ...] [--json]
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

SUPPORTED = "SUPPORTED"
PARTIAL = "PARTIAL"
UNSUPPORTED = "UNSUPPORTED"
CONTRADICTED = "CONTRADICTED"
OFF_TOPIC = "OFF_TOPIC"

# Thresholds on weighted coverage (0..1). Tuned by hand on the cases in cases/.
SUPPORTED_AT = 0.75
PARTIAL_AT = 0.40
NEGATION_CONFLICT_AT = 0.50   # need this much overlap before a negation mismatch means "contradicts"
NUMBER_CONFLICT_AT = 0.40     # ...and this much before a different number means "contradicts"
OFF_TOPIC_BELOW = 0.15        # share of the claim's words found anywhere in the reference

STOPWORDS = set("""
a an the and or but if of to in on at by for with from as is are was were be been being
it its this that these those you your yours we our us they their them he she his her i me my
can could will would shall should may might must do does did has have had will just also
any all some every each there here than then so such very only usually typically generally
about into over under after before up down out what which who whom how when where why
please note simply
get gets got go goes going back like anything anyone else thing things way make makes
""".split())

# Negation markers. Kept out of the content words and tracked separately.
NEGATIONS = {"not", "no", "never", "cannot", "can't", "won't", "isn't", "aren't",
             "don't", "doesn't", "without", "ineligible", "none", "nor"}

WORD_NUMBERS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "fourteen": "14", "fifteen": "15", "twenty": "20", "thirty": "30",
    "sixty": "60", "ninety": "90", "hundred": "100",
}

# A tiny synonym table, applied after stemming. Deliberately small: every entry
# is a guess about how the answer might paraphrase the policy.
SYNONYMS = {"buy": "purchas", "bought": "purchas", "charg": "fee", "cost": "fee",
            "money": "refund", "reimburs": "refund", "send": "return"}

TOKEN_RE = re.compile(r"\$?\d+(?:\.\d+)?%?|[a-z]+(?:'[a-z]+)?")
SENTENCE_RE = re.compile(r"(?<=[.!?;])\s+|\n+")


def stem(word: str) -> str:
    """Very light suffix stripping so 'returns', 'returned' and 'return' match."""
    for suffix, repl in (("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)] + repl
            break
    if word.endswith("e") and len(word) > 3:
        word = word[:-1]
    return SYNONYMS.get(word, word)


@dataclass
class Text:
    raw: str
    words: set[str]
    numbers: set[str]
    negated: bool


def analyse(sentence: str) -> Text:
    words, numbers, negated = set(), set(), False
    for tok in TOKEN_RE.findall(sentence.lower()):
        if tok in NEGATIONS:
            negated = True
        elif tok[0].isdigit() or tok[0] == "$":
            numbers.add(tok.lstrip("$").rstrip("%"))
        elif tok in WORD_NUMBERS:
            numbers.add(WORD_NUMBERS[tok])
        elif tok not in STOPWORDS and len(tok) > 1:
            words.add(stem(tok))
    return Text(sentence.strip(), words, numbers, negated)


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_RE.split(text) if s and len(s.strip()) > 2]


@dataclass
class ClaimResult:
    claim: str
    verdict: str
    score: float
    evidence: str | None
    reason: str
    unmatched_words: list[str] = field(default_factory=list)


@dataclass
class Report:
    overall: str
    claims: list[ClaimResult]
    missing_facts: list[str]


class Checker:
    def __init__(self, reference: str):
        self.sentences = [analyse(s) for s in split_sentences(reference)]
        self.all_words = set().union(*(s.words for s in self.sentences)) if self.sentences else set()
        n = len(self.sentences)
        df: dict[str, int] = {}
        for s in self.sentences:
            for w in s.words:
                df[w] = df.get(w, 0) + 1
        self._df, self._n = df, n

    def weight(self, word: str) -> float:
        # Words the reference never uses get the highest weight.
        return math.log((self._n + 1) / (self._df.get(word, 0) + 1)) + 1

    def coverage(self, claim: Text, ref: Text) -> float:
        if not claim.words:
            return 1.0 if claim.numbers and claim.numbers <= ref.numbers else 0.0
        total = sum(self.weight(w) for w in claim.words)
        hit = sum(self.weight(w) for w in claim.words & ref.words)
        return hit / total

    def overlap(self, claim: Text, ref: Text) -> float:
        """How much the two sentences talk about the same thing, from either side.

        A claim that repeats most of a policy sentence and adds a few words is
        still about that sentence, so conflicts are judged on whichever
        direction overlaps more.
        """
        return max(self.coverage(claim, ref), self.coverage(ref, claim))

    def check_claim(self, sentence: str) -> ClaimResult:
        claim = analyse(sentence)
        if not self.sentences:
            return ClaimResult(sentence, UNSUPPORTED, 0.0, None, "empty reference")

        def rank(ref: Text):
            return (self.coverage(claim, ref), len(claim.numbers & ref.numbers))

        best = max(self.sentences, key=rank)
        score = round(self.coverage(claim, best), 2)
        unmatched = sorted(claim.words - best.words)
        odd_numbers = sorted(claim.numbers - best.numbers)
        in_doc = (len(claim.words & self.all_words) / len(claim.words)) if claim.words else 1.0

        def result(verdict, reason):
            return ClaimResult(sentence, verdict, score, best.raw, reason, unmatched)

        same_topic = self.overlap(claim, best)
        if same_topic >= NEGATION_CONFLICT_AT and claim.negated != best.negated:
            side = "the answer" if claim.negated else "the reference"
            return result(CONTRADICTED, f"only {side} negates this")
        if same_topic >= NUMBER_CONFLICT_AT and odd_numbers and best.numbers:
            return result(CONTRADICTED,
                          f"answer says {', '.join(odd_numbers)}; reference says {', '.join(sorted(best.numbers))}")
        if in_doc < OFF_TOPIC_BELOW:
            return ClaimResult(sentence, OFF_TOPIC, score, None,
                               "almost none of these words appear in the reference", unmatched)
        if score >= SUPPORTED_AT and not odd_numbers:
            return result(SUPPORTED, "reference covers this claim")
        if score >= PARTIAL_AT:
            extra = unmatched + odd_numbers
            return result(PARTIAL, "reference does not mention: " + ", ".join(extra))
        return result(UNSUPPORTED, "no reference sentence backs this claim")

    def missing_facts(self, answer: str, required: list[str]) -> list[str]:
        """Required facts (short phrases) the answer never states."""
        ans = analyse(answer)
        missing = []
        for fact in required:
            f = analyse(fact)
            words_ok = not f.words or len(f.words & ans.words) / len(f.words) >= 0.6
            if not (words_ok and f.numbers <= ans.numbers):
                missing.append(fact)
        return missing

    def check(self, answer: str, required: list[str] | None = None) -> Report:
        claims = [self.check_claim(s) for s in split_sentences(answer)]
        verdicts = {c.verdict for c in claims}
        if verdicts == {SUPPORTED}:
            overall = SUPPORTED
        elif CONTRADICTED in verdicts:
            overall = CONTRADICTED
        elif verdicts & {SUPPORTED, PARTIAL}:
            overall = PARTIAL
        elif verdicts == {OFF_TOPIC}:
            overall = OFF_TOPIC
        else:
            overall = UNSUPPORTED
        return Report(overall, claims, self.missing_facts(answer, required or []))


def format_report(report: Report) -> str:
    lines = [f"Overall: {report.overall}", ""]
    for i, c in enumerate(report.claims, 1):
        lines.append(f"[{c.verdict}] (score {c.score:.2f}) {c.claim}")
        lines.append(f"    why: {c.reason}")
        if c.evidence:
            lines.append(f"    closest reference: {c.evidence}")
    if report.missing_facts:
        lines += ["", "Required facts the answer left out:"]
        lines += [f"  - {f}" for f in report.missing_facts]
    return "\n".join(lines)


def _read(arg: str) -> str:
    p = Path(arg)
    return p.read_text() if p.is_file() else arg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("reference", help="reference document (file path or text)")
    ap.add_argument("answer", help="AI answer (file path or text)")
    ap.add_argument("--require", nargs="*", default=[], help="facts the answer must include")
    ap.add_argument("--json", action="store_true", help="print JSON instead of text")
    args = ap.parse_args(argv)

    report = Checker(_read(args.reference)).check(_read(args.answer), args.require)
    print(json.dumps(asdict(report), indent=2) if args.json else format_report(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())

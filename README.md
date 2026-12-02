# claim-checker

Give it a reference document and an AI answer. It splits the answer into claims and labels each one:

| Verdict | Meaning |
|---|---|
| `SUPPORTED` | A reference sentence covers the claim |
| `PARTIAL` | Part of the claim is in the reference and part is not (it lists the words it could not find) |
| `UNSUPPORTED` | No reference sentence backs it |
| `CONTRADICTED` | It matches a reference sentence but flips a negation or changes a number |
| `OFF_TOPIC` | Almost none of its words appear in the reference |

It can also flag **required facts the answer left out** (`--require`).

**Live demo:** https://ankityadav2809.github.io/claim-checker/ (runs the real `checker.py` in the browser via Pyodide)

Python 3.10+, standard library only. No API keys, no installs.

## Run it

```bash
python3 -m unittest -v          # all tests, including the example cases
```

```bash
python3 checker.py cases/policy.txt "Final sale items can be returned. Refunds take 5 to 7 business days."
```

```
Overall: CONTRADICTED

[CONTRADICTED] (score 1.00) Final sale items can be returned.
    why: only the reference negates this
    closest reference: Items marked as final sale cannot be returned.
[PARTIAL] (score 0.66) Refunds take 5 to 7 business days.
    why: reference does not mention: tak
    closest reference: Refunds are issued to the original payment method within 5 to 7 business days after we receive the return.
```

Both arguments can be a file path or literal text. Add `--json` for machine-readable output, or `--require "within 30 days" "original payment method"` to check for missing facts.

## How it works

All the code is in [`checker.py`](checker.py), about 200 lines.

1. **Split** the answer into claims and the reference into sentences (on `.` `!` `?` `;` and newlines; `$5.99` stays whole).
2. **Normalise** each sentence into content words (stopwords dropped, light suffix stemming, a tiny synonym table), a set of numbers (`thirty` → `30`, `$50` → `50`), and a negation flag (`not`, `cannot`, `never`, …).
3. **Match** each claim to the reference sentence that covers the most of its words. Words are weighted by how rare they are in the reference (IDF). Common policy words like "return" count for little, and words the reference never uses count the most. As a result, "you can drop returns at our physical stores" does not look supported just because it says "returns".
4. **Look for conflicts** with that sentence. A negation on one side only, or numbers that differ, makes the claim `CONTRADICTED`, but only when the two sentences clearly cover the same thing (measured in both directions).
5. **Set thresholds** on the score to choose the verdict. The cutoffs are constants at the top of the file.

## The cases

The reference is [`cases/policy.txt`](cases/policy.txt), a made-up returns policy. The cases are in [`cases/cases.json`](cases/cases.json), each with its expected verdicts:

| Case | Answer (short) | Expected |
|---|---|---|
| supported | 30-day full refund; back to original payment in 5–7 business days | SUPPORTED |
| not_supported | 10% discount code; drop returns at physical stores | UNSUPPORTED |
| in_between | 30-day refund **and** we'll email a prepaid label | PARTIAL |
| contradicts | final sale returnable; free shipping over $25; refunds in 24 hours | CONTRADICTED ×3 |
| off_topic | company founded in 2009 by climbers | OFF_TOPIC |
| missing_fact | true, but leaves out "30 days" and "original payment method" | SUPPORTED + 2 missing facts |

## Checking my own work

My first run passed 4 of the 6 cases. The two failures were real weaknesses, not mistakes in the expected answers:

- "The refund **goes back** to your original payment method…" was marked `PARTIAL` because "goes back" isn't in the policy. **Fix:** treat filler verbs like get, go and back as stopwords.
- "Final sale items can be returned **like anything else**" was not caught as a contradiction. The filler pushed the claim's overlap score below the conflict cutoff. **Fix:** judge conflicts on overlap in *both* directions. The claim repeats 4 of the 5 words in "Items marked as final sale cannot be returned", so the two are clearly about the same rule.

Then I tried new sentences I had not tuned on. That found the failures below.

## Where it gets it wrong

These three are in `test_checker.py` as `expectedFailure` tests. Each one asserts the *correct* verdict, so the weakness stays visible in every run:

1. **Dropped conditions.** "Return shipping is free on every order" → `SUPPORTED`. The policy says free *only over $50*. The checker asks whether the claim's words are in the reference, never whether the reference adds a limit the claim leaves out. This is the most dangerous gap, because overgeneralising is a common way models go wrong.
2. **A made-up rule hidden by a true one.** "Damaged items can be returned within 90 days of delivery, but only with a receipt" → `SUPPORTED` (0.78). Most of the sentence is true, so the invented receipt rule doesn't pull the score down far enough.
3. **One-word swaps.** "within 30 days of *purchase*" → `SUPPORTED`, although the policy says *delivery*. Every word but one matches.

It also errs the other way, flagging true answers as unsupported, because it has no real grasp of synonyms. "Opened software is not *refundable*" → `PARTIAL` (the policy says "not eligible for return"), and "a *month*" doesn't match "30 days".

## One thing I'd change

**Split claims into smaller parts, and check conditions in both directions.** Failures 1 and 2 share a cause: a sentence is the wrong unit. I'd split each claim on "but / only / if / unless / for orders over…" so a made-up condition is checked on its own. I'd also flag any condition in the matched reference sentence (a number, "only", "over $X", "unless") that the claim leaves out. That stays deterministic and targets the most harmful errors.

After that, the next step would be swapping word overlap for a small local entailment model (an NLI cross-encoder). It would catch paraphrases and the purchase/delivery swap. I'd keep the number and negation checks as hard rules on top, because they are exact and easy to explain.

## Files

```
checker.py        the checker and CLI
index.html        live demo page (loads checker.py with Pyodide)
test_checker.py   case tests, unit tests, known-weakness tests
cases/policy.txt  reference document
cases/cases.json  example answers with expected verdicts
```

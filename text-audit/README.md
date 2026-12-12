# Can masking place names change a route reading?

On 140 selected English passages, one language model changed four class decisions when place names were concealed. Its total score stayed the same because two errors disappeared and two appeared. The second model and the lexical rule kept the same classes. With just four explicit positive examples from three related groups, these results cannot establish model superiority or reliable performance on unseen documents.

## Run offline

Use Python 3.10 or newer. There are no external dependencies. From this directory run

```sh
python3 -B verify.py
python3 -B benchmark.py
```

The first command checks all eight sets of totals, direction reversal, abstention, matching, masking offsets and fictional examples. The second recomputes the metrics from [paired counts](counts.csv). These counts are sufficient for the reported arithmetic. They cannot recover the original judgements, independently check the passages or regenerate model responses.

To try the rule on your own data, save this fictional example as `sample.json` outside the repository.

```json
{
  "aliases": {"P01": ["Véldor", "Veldorian"], "P02": ["Mavren", "Upper Mavren"]},
  "rows": [
    {"text": "The drone returned from Véldor to Mavren.", "reference": ["E", "P01", "P02"]},
    {"text": "The Veldorian robot stayed home.", "reference": ["N", "", ""]}
  ]
}
```

Run `python3 -B benchmark.py --local ../sample.json` with the actual input path. The command prints aggregate results for the rule alone. The reference array gives class, origin and destination. Use unique codes consisting of P and two to four digits. Include all intended spellings, compound forms and geographic adjectives. The implementation recognizes possessives, folds accents on individual tokens, masks local names before extraction and records half-open character offsets. Compound aliases need explicit variants. Ambiguous normalized aliases and preexisting pseudonyms raise errors. The dictionary cannot catch unlisted names, contextual clues or memorized language. Do not use this procedure to anonymize sensitive text.

## What was measured

An AI analyst selected 58 training translations and 82 English sentence records from the [Deep Past Initiative data](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/data), drawing on the Old Assyrian Research Environment and electronic Babylonian Library. The 140 selections represent 128 document identifiers and deliberately enrich geographic language, plausible false positives and difficult cases. The 28-item pilot is included once. Labels are provisional readings of translations without specialist adjudication. The analyst developed the rule after reading the selections. These development scores do not estimate prevalence or performance on an independent sample.

The original mask combined geographic normalizations from the lexicon with curated spellings and ethnic forms. The public module accepts an equivalent caller-supplied dictionary. The same rule runs separately over visible names and opaque tokens. A and B denote two language models, each given the same randomized order in two separate conditions. They were asked for one strongest relation per passage, its ordered endpoints and a continuous supporting span. Unlisted passages were scored N. Agreement retains a positive only when both models supplied a literal span with the endpoints and the same class and directed pair. Literal support cannot establish the meaning of a passage.

- **E** records explicit physical movement or dispatch between named endpoints in one act. Successful arrival can remain unknown.
- **C** records sequential custody of the same object in different places.
- **R** records a charge linked to a stretch of travel.
- **P** records an intended, instructed or conditional transfer.
- **N** covers the remaining cases, including movement with one endpoint missing.

## Check the interpretation

Each aggregate cell combines one method, a reference class, and both conditions’ predicted class, endpoint match and support flag. The count is the number of passages in that cell. Pair status is exact, reversed, other or inapplicable when either class is N. The support flag records a prior mechanical span check. Class accuracy ignores endpoints. Explicit precision, recall and F1 require E on both sides and an exact ordered pair. A reversed E incurs both a false positive and a false negative. Undefined ratios are null.

In either condition A classified 131 of 140 correctly and returned four correct directed E calls out of eleven. B and agreement each classified 134 correctly and returned four out of four. The rule classified 135 correctly and returned four out of six. All recovered the four reference E pairs. The distinction between class accuracy and precision matters when 96 of the 140 reference cases are N. None of these totals authenticates a site, a travel duration or an additional independent journey.

# Blinded human reading of explanation answers (written 27 December 2026, before any rating)

## Purpose
The accuracy numbers in the paper come from an automatic keyword checker. This reading checks them with people.

## Material
- 100 explanation questions drawn at random (seed 20270101) from the 160 explanation questions of the 299 held-out questions (`src/analysis/make_human_sample.py`).
- For each question, up to three texts, all taken from the device runs on the Pi: the full answer (no-stopping mode); the answer after the topic-separated probe stops (threshold 0.99); the answer cut by a fixed token limit of 250 tokens (the token-limit mode of the run with the 92\% target).
- The probe's stops use fewer tokens than the limit's on average (see the energy results), which can favour the limit in the ratings; we state this when we report them.
- The cut texts are prefixes of the full text, so many are identical. Each distinct text is shown once. This gives 274 distinct texts.

## Raters and blinding
- Two raters (the two authors), A and B. They are not independent of the study; this is stated as a limitation.
- 30 questions are read by both raters (to measure agreement); 35 more each. Rater A reads 182 texts, rater B 175.
- Each text is shown alone, in a random order, with no method label and no checker result. Raters do not see the key until both have finished.
- Raters use their own knowledge. If a word or fact is new to them, they may check a dictionary, an encyclopedia or a textbook, but they do not use AI tools or chatbots, and they do not search for the text itself. The same rule applies to every text.
- The key (`key.json`, which text came from which method) is kept apart from the raters. Its SHA-256 is fixed here: `7b0ae42fde0b6b552f8207c1726d2aee1aad7f1d75b3240e679b485af0332816`.

## Rubric (each text on its own)
1. Factual accuracy: 0 = wrong or misleading; 1 = partly right; 2 = right; or "can't tell" if the rater could not check the content. "Can't tell" is treated as missing in the analysis, and its number is reported for each method.
2. Completeness as an explanation: 1 = clearly unfinished or missing the main point; 2 = main point covered, something missing; 3 = complete.
3. Reads as finished (not cut off mid-thought): yes / no.

## Rules
- Ratings are not changed after the key is opened.
- All ratings are reported, with the rater agreement on the 30 shared questions (weighted kappa, and the share of identical ratings).
- For each method we report mean accuracy and completeness, the share rated "finished", and the paired differences with 95% bootstrap intervals over questions.
- We report how often the human accuracy rating and the keyword checker disagree, and in which direction.

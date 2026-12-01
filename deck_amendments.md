# Deck update + what the MLflow store revealed (2026-12-01)

`SDPO_deck_updated.pdf` — 17 slides. The original deck was a Chromium-printed
HTML deck at 1440 × 810 pt. Original pages 1–8 are carried over byte-exact via
`qpdf`; page 9 is rewritten and pages 10–17 are new. Source for the new slides is
in `sdpo_deck_new_slides.zip` (HTML + Playwright render script + a checker).

Fonts matched exactly: EB Garamond / IBM Plex Sans / JetBrains Mono
(`apt install fonts-ebgaramond fonts-ibm-plex fonts-jetbrains-mono`). Palette
sampled from the original PDF: ink `#16211e`, paper `#f6f5f1`, muted `#eceae3`,
mint `#8fc9b4`, green `#0f6e56`, rust `#b4532b`.

## Slides
9 (rewritten) claims → verdicts · 10 DNA architecture+code · 11 coder
architecture+code · 12 DNA results table · 13 stage trajectory · 14 code results
table · 15 the grader bug · 16 MLflow screenshots · 17 closing.

`check_deck.py` re-derives all 67 figures on the new slides from `mlflow.db` and
asserts each appears in the HTML. All pass.

## Findings from mlflow.db that are NOT yet in the paper

**1. A published reference exists for the coder model.** Every code eval run logs
`published_humaneval_pass1 = 20.8`, `published_humaneval_pass10 = 38.4`,
`published_mbpp_pass1 = 16.7`, `published_mbpp_pass10 = 38.4`. So our baseline
(16.46%) sits ~4.3 points *below* the model's own published pass@1, and the
re-graded SDPO run (24.39%) sits above it. The paper never mentions this
reference.

**2. The DNA pretrained baseline reproduces the paper almost exactly**, before any
alignment. Means over 3 seeds vs the paper's pretrained row: Pred-Activity
0.159 / 0.170, ATAC 1.61 / 1.50, 3-mer −0.049 / −0.061, App-Log-Lik
−261.36 / −261.00. The gap therefore opens *during* alignment, not at the start.
This bears directly on the four hypotheses.

**3. The DNA run is three stages, not one.** Means over seeds:

| stage | Pred-Act | ATAC % | 3-mer | App-Log-Lik | max ident | 6-mer ent |
|---|---|---|---|---|---|---|
| pretrained | 0.159 | 1.61 | −0.049 | −261.36 | 0.407 | 11.61 |
| stage 1 | 4.514 | 80.52 | 0.959 | −257.18 | 0.440 | 10.88 |
| stage 2 | 5.568 | 95.62 | 0.939 | −256.54 | 0.457 | 10.81 |
| stage 3 | 5.766 | 96.51 | 0.928 | −255.99 | 0.462 | 10.77 |

The climb flattens after stage 2. Note likelihood *rises* from the pretrained
−261.4 to −256.0 — alignment improves it, just less than the paper's −246.

**4. The baseline p2 syntax bucket is 48**, against 42 for stage 1. Concrete
support for "the baseline carries the same grader bias", which the paper
currently states only as likely.

**5. There is a timeout label.** Stage 1 is 33 pass / 42 syntax / 88 fail /
1 timeout, and re-graded 40 / 4 / 119 / 1. The paper's figure and appendix table
fold the timeout into "other failure" (89 and 120). Correct as grouped, but the
timeout should be named.

**6. Tier-0 diagnostics have values**: duplicate rate 0.0 at every stage, max
pairwise identity 0.407 → 0.462, 6-mer entropy 11.61 → 10.77 bits. The paper
describes these as recorded but reports none of them.

**7. Hardware split.** DNA ran on 1 × TPU v5 lite (46.4 min/seed), not the T4 —
only the code track used the T4 (14.56 GB, torch 2.14.1+cu130). The paper's
single-GPU framing covers the code track and the DNA *evaluation* pipeline; the
DNA training runs in the store are TPU.

Per the user's instruction these went into the deck first; the paper has not yet
been revised for any of them.


# ICML paper and deck: DNA-led version (2026-12-01)

Current state after three revisions. Paper source in
`sdpo_reproduction_icml2026_source.zip`, deck source in
`sdpo_deck_new_slides.zip`.

- **Paper**: 13 pages, 9-page body, 0 overfull boxes, 0 undefined refs.
  Build: `python3 figures.py` then `pdflatex → bibtex → pdflatex ×2`.
- **Deck**: 16 slides. Original pages 1–8 preserved byte-exact via `qpdf`;
  pages 9–16 generated from `new_slides.html` through Chromium.

## Authors and format
Vijay Samuel (2026901007), Sourab Kumar Panchanan (2025901007), IIIT Hyderabad.
Roll numbers inside `\icmlauthor{}`; drop the parentheses for a venue
submission. `\usepackage[preprint]{icml2026}` so names render. Vijay's e-mail is
a `FILL IN` comment.

## Revision 3 — grader material removed, DNA promoted

Decided: report **24.39% alone** (drop our own 16.46% baseline entirely), and
restructure **DNA-led with the coder work as a short second application**.

The reason the baseline had to go rather than stay: 16.46% came from the
superseded evaluation path and 24.39% from the current one, so presenting them
together would have shown a ~7.9 point gain against a real ~3.7. Our baseline's
completions were never retained, so it cannot be rescored. **If anyone later
re-runs the baseline generation (~75 min on a T4) under the current grader, a
genuine paired comparison becomes possible and §9 should be rewritten to carry
it.**

- **Title** → "Landing on a Dominated Point: A Reproduction of Stepwise
  Preference Optimisation for Regulatory DNA". Running head → "A
  Dominated-Point Reproduction of Stepwise Preference Optimisation for DNA".
- **§9** → "A transfer check on a coder model", ~40% shorter. Headline is
  24.39% (40/164) against the published 20.8%, framed as a demonstration that
  the objective travels, not a measured improvement. Explicit "What this does
  not establish" paragraph: no paired baseline, ±3.4 pp at n=164, contamination
  unchecked.
- **Removed**: the grader-audit subsection, the label-migration table, Figure 3
  (`fig_code.pdf`), the "hackable reward" paragraph, the three bug-derived
  protocol rules, and all harness/lstrip/syntax-bucket discussion. The protocol
  section keeps one neutral rule, "keep the samples, and grade paired".
- **Narrative spine** replaced. Was "both tracks failed the same way — a scalar
  satisfied for the wrong reason". Now DNA-led: a mixed result becomes specific
  only after verifying the starting point, tracing the path, and plotting the
  two axes against each other.
- **Deck**: grader-bug slide deleted (9 new slides → 8); the coder results
  slide became "Does the objective travel?"; the closing slide is DNA-led. The
  repo-tree annotation pointing at the bug was removed from the architecture
  slide. The **coder MLflow screenshot was dropped** from the tracking slide
  because it displays the 16.46 baseline we no longer report — the DNA
  screenshot is now featured full-width. `shot_code_t.png` is still in the zip
  if it should go back.

## Revision 2 — findings from mlflow.db (retained)
- **Title** dropped "Single-GPU": all three DNA seed runs are JAX on
  `1 x TPU v5 lite`; only the coder check and the evaluation/asset pipeline used
  a T4. §4 states both; Limitations notes the JAX path is unisolated.
- **§5.2 + Table 2 + Figure 3**: the pretrained control matches the reference
  (0.159/0.170 activity, −261.36/−261.00 nats), localising the gap to alignment;
  the three-stage trajectory flattens after stage 2; Tier-0 values reported
  (zero duplicates, identity 0.407 → 0.462, 6-mer entropy 11.61 → 10.77).
- **Likelihood rises, it is not spent** (−261.36 → −255.99 ours, −261.00 →
  −246.00 reference). There is no reward–naturalness trade on this benchmark.
  This contradicted §6's original premise, which was rewritten, as was the claim
  that the aligned sequences are "markedly less probable"; H2's diagnostic in §7
  is now framed as a test rather than support.

## Reproducibility of the numbers
`summary.json` (Table 1, Figure 1), `dna_stages.json` (Table 2, Figure 3),
`code_summary.json` (§9) are extracts from `mlflow.db`. `check_paper.py`
re-derives **69** figures and `check_deck.py` **52**, assert each appears in the
source, and additionally **fail if superseded evaluation numbers or the words
harness/lstrip reappear**. All pass.

## Open items
- Our coder baseline under the current grader does not exist; §9 claims no
  improvement as a result.
- The run's 240 prompts are unchecked for HumanEval overlap.
- MBPP has no baseline under the working sampler and needs output extraction.
- `sdpo`, `opendllm`, `dream` bib entries are `FILL IN`; the SDPO paper being
  reproduced is still uncited.
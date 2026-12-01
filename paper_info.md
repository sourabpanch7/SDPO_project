# ICML paper revision: two-track version (2026-12-01)

The reproduction paper was rewritten from a DNA-only report into a two-track
paper. Source lives in `sdpo_reproduction_icml2026_source.zip`; built with
`pdflatex → bibtex → pdflatex ×2`. 12 pages total, 8-page main body (ICML limit),
0 overfull boxes, 0 undefined refs.

## Changes made
- **Authors**: Vijay Samuel (2026901007) and Sourab Kumar Panchanan (2025901007),
  IIIT Hyderabad. Roll numbers are carried inside `\icmlauthor{}` names; drop the
  parentheses for a venue submission. Style switched to
  `\usepackage[preprint]{icml2026}` so names render — it was in blind mode.
  Correspondence is Sourab's address; Vijay's e-mail is a `FILL IN` comment.
- **Title**: "Landing on a Dominated Point: Single-GPU Stepwise Preference
  Optimisation for Regulatory DNA and Code". T4 framing kept.
- **§5 DNA sequence generation** (was §Results): the three-seed table unchanged,
  plus §5.2 on the run record — per-seed parent runs, per-checkpoint nested runs,
  294-point stage-1 loss series, Tier-0 diagnostics per checkpoint. One sentence
  notes the JAX port produced those training runs while Table 1 is from the T4
  pipeline.
- **§9 Preference optimisation on a coder model** (new): setup and p2 sampler,
  the wiring hazards, the objective as implemented (Eq. 4–5), the stage-1 LoRA
  run, Table 3, the grader audit, and the scope paragraph.
- **§4** now covers both tracks: the fp16 probe, the two-experiment store, the
  module split and the 127/100/15 offline-check counts.
- **Appendices**: A moved A1 and A3/B1 out of the body; C is new (code-track
  config, precision policy, label-migration table, live assertions, offline
  verification).
- **Bib**: added `humaneval`, `mbpp`, `opendllm`, `dream`. Web search was
  disabled for the org, so these carry the same "verify before submitting" note
  as the rest of the file.

## Headline framing decision
Report both graders, claim neither. Table 3 gives 16.46% (baseline, harness) and
20.12% / 24.39% (stage 1, harness / re-graded), with an explicit sentence
claiming no improvement. Justification in the text: the baseline's completions
were not retained, and the unpaired difference carries ~4.3 pp of standard error
against an observed 3.7 pp.

## Reproducible numbers
`figures.py` now reads `code_summary.json` as well as `summary.json` and prints
every statistic quoted in §9 — rates, binomial standard errors (2.90 / 3.13 /
3.35 pp), the unpaired difference s.e. (4.26 pp), and the 33 + 6 + 1 = 40 audit
arithmetic. A checker re-derives 32 quoted figures from the two JSONs and
asserts each appears in `paper.tex`; all pass.

## Open items the paper now states in print
- Baseline p2 samples were never retained, so 16.46% cannot be re-graded.
- Whether the training-reward executor shared the harness's `lstrip` is
  unconfirmed; the paper presents reward-hacking of the grader as a possibility,
  not a measured effect.
- The stage-1 run's 240 prompts have not been checked for HumanEval overlap
  (the current 374-prompt MBPP set has been, against MBPP test splits only).
- MBPP has no baseline under the working sampler and needs output extraction.
- The `sdpo` bib entry is still `FILL IN` — the SDPO paper being reproduced is
  uncited.
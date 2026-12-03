# sdpo_dna_colab_improvements.ipynb (BL-013 to BL-018)

> Since the split into modules this code is `sdpo_dna/colab/improvements/` with its checks in `sdpo_dna/colab/checks/improvement_checks.py`.

Added 2026-11-28. Built from `sdpo_dna_colab_execution.ipynb` (50 cells; 10 new, 4 edited, none removed).

## What it implements
All eleven proposals from *SDPO DNA: Proposals to Improve the Metrics on a Colab T4*:
A1 pessimistic strand-symmetric reward, A2 rank pairing with a gap quantile, A3 saturating reward capped at natural activity; B1 beta controller anchored to measured log-likelihood, B2 branch-point pairs with step weighting, B3 resumable rounds, B4 LoRA adapter-toggle reference; C1 best-of-N on a combined score, C2 particle resampling, C3 remasking polish, C4 frontier plus `curve_dominates` and the three success gates; and the Tier-0 diagnostics.

## Design decisions
- **Backend seam.** Nothing imports torch. Proposals talk to a small interface; `_FakeImprovementBackend` drives the checks. `UpstreamImprovementBackend` implements only `seed`, `sample`, `score` — the eight methods needing BL-004/BL-005 are deliberately absent so `require_backend` names them before a run starts.
- **Defaults reproduce the baseline.** Variant `R0` resolves to the current recipe, so ablations are fair. `IMPROVEMENT_VARIANTS` encodes the plan's R0–R7 run table.
- **Step weighting has two bases.** The document's formula (`commit`, weight by tokens written) favours late steps under a cosine schedule; its stated reasoning (`mask`, weight by what is still masked) favours early steps. Both are implemented; ablate, don't assume.
- **Schema.** New `reward`, `preference`, `inference` groups plus training fields. Tuple coercion generalised to float and string tuples with opt-in `length`/`ascending`; `lt` added to the domain checks.

## State
25 new offline checks pass (B13–B18); no regression in the 113 pre-existing rows. Two source-scan checks report NOT RUN outside interactive IPython, as the existing equivalents do. Live cells stop with named reasons until the upstream clone and patches land.
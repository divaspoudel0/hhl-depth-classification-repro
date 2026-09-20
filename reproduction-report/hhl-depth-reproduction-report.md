# Reproduction of arXiv:2505.22454 — Depth-Based Matrix Classification for the HHL Quantum Algorithm

**Strongest result first: the paper's Figure 1 ideal-depth curve reproduces almost exactly.** At 128×128 our measured full HHL depth is **14,395,383 gate layers**, against the paper's "surpassing $1.4\times10^{7}$" — uncensored, with the same implementation (Qiskit `HHL`, `qiskit==0.42.1`). The classifier claims split: the iris well-suited rate reproduces (86.3% vs ~80%), but the paper's class balance and both iris transfer tables cannot be reproduced at the scale this machine affords, because every randomly generated 4×4 and 8×8 matrix we measured falls below the paper's $10^6$ cutoff. A 16×16 probe node then tested whether the paper's largest size restores the balance: it does split the classes (68.4% well-suited at $10^6$), the classifier trains at the paper cutoff, but iris transfer collapses to predict-all-positive — the one paper effect (exact-κ transfer, Table IV dataset 1) that does not appear here.

Code and live experiment tree: <https://github.com/divaspoudel0/hhl-depth-classification-repro> (`main` = baseline code; one branch per experiment node). All computation ran in the molab sandbox (20 cores, 160 GB RAM); this machine only orchestrated and stored code. Run ids below refer to the OpenResearch tree (`paper-scale-1e6-cutoff`, `balanced-cutoff-2564`, `iris-transfer-and-like-for-like`, `16x16-paper-scale-probe`).

## Verdicts, claim by claim

| # | Paper claim | Paper evidence | Observed here | Verdict |
|---|---|---|---|---|
| C1 | Fig. 1: ideal-matrix HHL depth exceeds $1.4\times10^{7}$ at 128×128 | ">1.4e7 computational steps for 128×128" | **14,395,383** at 128×128 (uncensored) | **Reproduced** |
| C2 | Figs. 4–5: depth grows with size, sparsity, and κ, in a step function of κ | step bands at κ doublings; exponential size growth | κ-bin medians double per κ doubling at every size (4×4: 1,904 → 345,986 across bins κ∈[1,2)…[512,1024)); size growth as in C1 | **Reproduced** |
| C3 | At cutoff $10^6$: 47.6% well-suited / 52.4% poorly suited; at $5\times10^5$: 36.2 / 63.8 | balanced split of 58,325 matrices, sizes 2–16 | 100% / 99.8% well-suited at sizes 4–8 (500 matrices); at 16×16: 68.4% @1e6, 50.6% @5e5 (79 usable of 80) | **Not reproduced numerically; mechanism confirmed** — balance is a large-size effect |
| C4 | Table II: accuracy D1 0.992 > D2 0.781 > D3 0.749 > D4 0.643 at cutoff $10^6$ | exact-κ features dominate; raw-data worst | single-class at $10^6$ for sizes 4–8 (untestable); at balanced cutoff 2,564: D3 0.917 > D1 = D2 0.910 > D4 0.892; at paper $10^6$ on 16×16 training: D1 0.833 > D3 0.688 > D2 0.646 (test n=16) | **Ordering not reproduced** under either operating point |
| C5 | Table III: at $5\times10^5$, D2–D4 improve over Table II | acc 0.994 / 0.848 / 0.842 / 0.755 | single negative sample at $5\times10^5$ (untestable); at substituted 10,000: D1 0.930 > D3 0.870 ≈ D2 0.867 > D4 0.850 | **Ordering reproduced** under substitution (D2/D3 within seed noise) |
| C6 | ~80% of 8,301 iris matrices are well-suited at $10^6$ | "approximately 80%" | **86.3%** (259/300; median depth 469,654, median κ 190) | **Reproduced** (within sampling/substitution differences) |
| C7 | Table IV: generic-trained classifiers on iris (D1 acc 0.978, D4 recall 0.210…) | transfer collapses without exact κ | 16×16-trained D1–D3 all predict every iris matrix positive: accuracy 0.863 (= majority rate), recall 1.000, specificity 0.000 | **Not reproduced** — transfer collapses completely; paper's exact-κ transfer (D1 0.978) absent |
| C8 | Table V: κ-matched "iris-like" training restores transfer (test D4 acc 0.773) | distribution-matched training helps | κ-matched set selected (109 matrices) but single-class at $10^6$; validation and test skipped | **Untestable with this generator at 4×4** (pool never reaches $10^6$) |

## C1 — Ideal depth scaling (Figure 1)

![Ideal HHL depth vs matrix size](images/ideal_scaling.svg)

Measured full depths (gate layers), all uncensored, single deterministic circuit per size (no uncertainty to plot): 234 (2×2), 463 (4×4), 14,630 (8×8), 92,763 (16×16), 530,420 (32×32), 2,866,181 (64×64), **14,395,383 (128×128)**. Growth per doubling settles to ≈5.0–5.4× for N ≥ 16 (fit over N ≥ 8: depth ≈ 90.5·N^2.48). The paper reports only the endpoint ("surpassing 1.4×10⁷"); ours lands at 1.44×10⁷. Measurement wall times on one core: 0.1 s → 5,881.6 s at 128×128 (98 min for that size alone; 2 h 03 min for the whole first baseline run including the depth stage).

Depth definition matters: we decompose repeatedly until **every gate is elementary** (no gate retains a definition). The paper's wording ("repeatedly decomposed until its measured depth becomes constant") is ambiguous — taken literally on the raw HHL circuit it stops at depth 4 — but our stricter reading matches the paper's own Fig. 1 anchor to within 3%, which validates the interpretation.

## C2 — Depth vs κ and size (Figures 4–5)

Median measured depth by κ bin (bins are powers of two, mirroring the paper's phase-estimation-register mechanism) doubles per bin at every size. For random 4×4 (n=400):

| κ bin | n | median depth |
|---|---|---|
| [1,2) | 75 | 1,904 |
| [2,4) | 129 | 1,904 |
| [4,8) | 85 | 2,564 |
| [8,16) | 57 | 5,270 |
| [16,32) | 29 | 10,680 |
| [32,64) | 13 | 21,498 |
| [64,128) | 5 | 43,132 |
| [128,256) | 2 | 86,398 |
| [256,512) | 3 | 172,928 |
| [512,1024) | 2 | 345,986 |

The first two bins share a median (same register size), then each κ doubling adds one phase-estimation qubit and roughly doubles depth — the paper's Fig. 4 step function, reproduced quantitatively. The same doubling appears at 8×8 (medians 19,218 → 940,184 across bins), at 16×16 (128,150 → 4,485,916), and for iris (116,754 → 1,881,242). One 16×16 matrix with κ ≥ 512 exceeded the 900 s cap during circuit *build*, before any decomposition round; it is recorded censored at raw depth 4 and dropped as unresolved, and is the single dropped row in the 16×16 set.

## C3 — Class balance at the paper cutoffs

![Depth distributions](images/depth_distributions.svg)

With 400 random 4×4 and 100 random 8×8 Hermitian matrices (κ ≤ 1000, median per-matrix measurement 0.62 s, 14 workers), **zero** matrices reach the $10^6$ cutoff (maximum observed: 940,184 at 8×8) and exactly **one** reaches $5\times10^5$. Positive (well-suited) rates: 1.000 at $10^6$, 0.998 at $5\times10^5$ — against the paper's 0.476 / 0.362 on 58,325 matrices spanning sizes 2–16. Two substitutions drive this, both disclosed:

- **Sizes:** the paper's balance is produced by its 16×16 stratum crossing $10^6$; our baseline generic set stops at 8×8 because a single random 16×16 decomposition costs minutes to hours. The 16×16 probe node (80 matrices, paper cutoffs) tests directly whether that stratum restores the split.
- **Generator:** our matrices overwrite the diagonal with U(0.5, 1.5) after symmetrization, making them diagonally dominant and hence better conditioned than the paper's (under-specified) generator at the same nominal κ ≤ 1000. Medians — depth 2,564 at 4×4 and 28,526 at 8×8, κ median well below the cap — quantify the shallowness. The iris matrices (no such dominance) reach median depth 469,654 at median κ 190, showing the measurement pipeline itself does produce paper-scale depths when matrices are not diagonally damped.

Censoring cannot explain the gap: 0 of 500 measurements were censored, and censored rows whose lower-bound depth already exceeded a cutoff would still be labelled negative under our rule (rows censored below a cutoff are dropped as unresolvable, never counted positive).

The 16×16 probe (80 matrices, same generator and cutoffs; median depth 276,308; median 160.3 s CPU per matrix; 14 censored at the 900 s cap, 1 dropped unresolved) restores both classes: **68.4% positive at $10^6$** (54/79 usable) and **50.6% at $5\times10^5$**. Its κ-bin medians cross the cutoff exactly where the paper's Fig. 5 curves do — [64,128): 1,118,232; [128,256): 2,240,794; [256,512): 4,485,916. So the mechanism (balance emerges at the largest size) is confirmed, but the paper's 47.6% overall still is not: a 16-only stratum of the paper's mix would need to be majority-negative to pull the pooled rate to 47.6% given smaller sizes are mostly positive, whereas ours is majority-positive — again consistent with the paper's generator producing deeper circuits at equal size/κ.

## C4/C5 — Classifier scores (Tables II and III)

At the paper's $10^6$ cutoff there is one class, so no Table II analogue exists here; at $5\times10^5$ there is one negative sample (the first attempt crashed `StratifiedKFold` on exactly that; repaired to a recorded skip). To test the *ordering* claim at feasible scale, the `balanced-cutoff-2564` node reuses the identical cached depth measurements and relabels at cutoff **2,564** (the measured 4×4 median depth; 32.8% positive pooled, 41.0% within 4×4) and **10,000** (71.2% positive pooled). Scoring: paper's MLP (5 hidden layers 512/256/256/256/256, ReLU, SGD lr 0.01 momentum 0.9 adaptive), 80/20 stratified split, mean ± s.d. over 3 seeds; positive = depth < cutoff = well-suited.

![Classifier accuracy by feature set](images/classifier_accuracy.svg)

At cutoff 2,564: accuracy D1 0.910, D2 0.910, D3 0.917, D4 0.892; F1 D1 0.849, D2 0.851, D3 0.862, D4 0.866 (D4 raw 4×4 has the best F1/recall and worst accuracy — the reverse bias pattern from the paper). The paper's dominant effect — exact κ (D1) near-perfect at 0.992 while D2–D4 trail — does **not** appear, because at this cutoff the label is almost perfectly confounded with matrix size (every 8×8 is negative; minimum 8×8 depth 19,218), so size-correlated features substitute for κ. D4 (4×4-only, raw features, no size variation) is the cleanest comparison and still far above the paper's D4 accuracy — consistent with a much easier effective task after the cutoff substitution. At cutoff 10,000 the ordering D1 > D3 ≈ D2 > D4 matches the paper's Table III ordering shape, again under different operating conditions. At the paper's own $10^6$ cutoff, trained on the 16×16 set (79 usable, test n=16 per seed, spreads are correspondingly wide): D1 accuracy 0.833 ± 0.106, D3 0.688 ± 0.051, D2 0.646 ± 0.059 — exact-κ D1 leads again, but D2/D3 swap relative to Table II and nothing approaches 0.99. These are therefore **not** confirmations of Tables II/III values; they show the ordering is cutoff-, confounding-, and generator-dependent, which the paper-scale numbers alone do not reveal.

## C6 — Iris well-suited rate

300 invertible iris matrices (4 samples drawn as rows, dilated to 8×8 Hermitian), measured with 14 workers in 1 h 34 min total (batch heartbeat to 5,400 s). **259/300 = 86.3%** fall below $10^6$ (median depth 469,654; median κ 190.4; range 108,838–1,881,242; 0 censored/dropped). Paper: ~80% of 8,301. Given the 27× smaller sample (binomial s.e. ≈ 2.0 points) and generator differences, this reproduces the claim's substance: iris-derived problems are usually, but not always, below the paper's cutoff.

## C7/C8 — Iris transfer (Tables IV and V)

With 16×16 generic training (both classes present), generic→iris transfer (Table IV analogue) **runs but collapses completely**: classifiers from feature sets D1, D2 and D3 all predict every one of the 300 iris matrices positive — accuracy 0.863 (exactly the iris majority rate), F1 0.927, recall 1.000, **specificity 0.000**, identical across feature sets (D4 is skipped: no 4×4 generic matrices in this training set). The paper's Table IV headline — exact-κ D1 transfers almost perfectly (acc 0.978, specificity 0.971) while D2–D4 degrade — does not appear: here even exact κ does not rescue transfer from 16×16 generic to dilated-8×8 iris features. The paper's qualitative lesson (generic and iris distributions differ enough that transfer fails without favourable features) survives; its quantitative pattern (errors concentrated in recall for D3/D4, near-perfection for D1) does not.

The iris-like stage (Table V analogue) remains **untestable with this generator**: the κ-matched training set (109 matrices selected from a 400-pool to match the iris κ-bin proportions [0.53, 0.277, 0.097, 0.047, 0.050]) is single-class at $10^6$ because our dense 4×4 pool depths never reach it, so validation and iris-test scores are recorded as skipped for every feature set. The paper's Table V effect — distribution-matched training restoring transfer, test D4 accuracy 0.773 — would require a 4×4 generator whose depths cross $10^6$ at iris-like κ values, which the diagonal-overwritten generator does not produce at any κ ≤ 1000 (maximum 4×4 depth observed: 345,986).

## Methods in one paragraph

Toolchain pinned to the paper's: `qiskit==0.42.1` (last release carrying `qiskit.algorithms.linear_solvers.HHL`), numpy 1.23.5, scikit-learn 1.3.2, pandas 1.5.3, Python 3.11, in the molab sandbox venv. Matrices: Hermitian, sparsity mask with per-row cap s ∈ [1, N], symmetrized Gaussian entries, diagonal overwritten U(0.5, 1.5), scaled to unit spectral norm, rejected unless κ ≤ 1000; uniform-superposition |b⟩. Depth: decompose to elementary gates, with early exit (labelled by lower bound) once depth provably exceeds $2.5\times10^6$, instruction count exceeds $4\times10^6$, or 900 s elapse (10,800 s for ideal matrices). Features: the paper's appendix families (structure/value/diagonal/κ-estimates, ≈104) for datasets 1–3, raw entries for dataset 4 (4×4 only), per Table I. Every number above is traceable to the run logs: runs `af093528` (baseline, EXIT:0), `61f9d1ef` (balanced), `c5c766c4` (iris, EXIT:0, 1 h 34 min), `380ff5db` (first baseline attempt, failed only at the alternate-cutoff classifier; repaired in place and rerun), and `12cc4062`→`5f31ac97` (16×16 probe: relay DNS failure at 59/80 while the remote job completed depth+classify, then an empty-subset transfer bug; repaired in place and rerun EXIT:0 on identical cached depths).

## Scale substitutions (complete list)

| Paper | Here | Why |
|---|---|---|
| 58,325 generic matrices, sizes 2–16 | 500 (400× 4×4, 100× 8×8); 80× 16×16 probe separately | one 20-core sandbox; 16×16 costs minutes–hours per matrix |
| Cutoffs 10⁶ / 5×10⁵ balanced | same cutoffs measured; classifier tested at 2,564 / 10,000 in the balanced node | at paper cutoffs the feasible set is single-class |
| 8,301 iris matrices | 300 draws (same seed protocol) | dilated 8×8 measurements ≈ 250 s CPU each |
| Iris-like selected from full selected pool | pool 400, selected 109 by κ-bin matching | same cap as above |
| Generator "random with sparsity condition, κ<1000" (details unspecified) | diagonal-overwritten symmetrized Gaussians | disclosed in code; shallower depths than paper's at equal size (see C3) |

## Runtime summary

| Stage | Wall time | Notes |
|---|---|---|
| Ideal sweep (7 sizes) | ≈2 h 00 min | dominated by 128×128 alone: 5,881.6 s |
| Generic depth, 500 matrices | ≈4 min (14 workers) | median 0.62 s/matrix; max < 900 s cap, 0 censored |
| Balanced classifier (cache replay + 24 MLP fits) | 2 min 09 s | depths reused from cache |
| Iris, 300 dilated + 400 pool | 1 h 34 min | transfers skipped (single-class), so no fits |
| 16×16 depth batch, 80 matrices | ≈37 min wall (14 workers) | median 160 s/matrix CPU; 14 censored at 900 s cap, 1 dropped; cache-replay rerun 1 min 00 s EXIT:0 |

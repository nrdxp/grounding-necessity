# Grounding Necessity & Routing Compression

**Finite information-theoretic conservation bounds on closed and routed statistical computation—machine-checked in Lean 4.**

> The Second Law of thermodynamics is to usable free energy as the Data Processing Inequality is to empirical signal.
>
> Modern statistical models are learned transducers operating as information refineries: they distill and reorganize structure already present in their inputs, while originating zero bits of unobserved empirical reality on their own. Across any finite-capacity bottleneck, selecting what matters and compressing what is known do not commute.

This repository contains two companion papers and their independent, audit-gated Lean 4 libraries (built on one shared finite foundation):

1. **Paper 1 — *Grounding Necessity*:** **[grounding-necessity.pdf](grounding-necessity.pdf)** (Quarto source: [docs/paper.qmd](docs/paper.qmd); Lean 4: `Grounding/` + [Audit.lean](Audit.lean), **39 headline theorems**, **349 audited declarations**). Establishes the **Additive Empirical Tollbooth**: closed computation originates zero new bits about unobserved reality $X$, and $b$ empirical bits across an external channel $E$ add at most $+b$ bits.
2. **Paper 2 — *Routing Compression*:** **[routing-compression.pdf](routing-compression.pdf)** (TMLR preprint LaTeX source: [docs/routing-compression.tex](docs/routing-compression.tex); Lean 4: `Complementarity/` + [AuditComplementarity.lean](AuditComplementarity.lean), **32 headline theorems**, **197 audited declarations**; synthetic PyTorch validation of Predictions 1–3: [experiments/](experiments/README.md)). Establishes the **Multiplicative Routing Lever**: under a finite bottleneck $Z \in \mathcal{Z}$ ($C = \ln |\mathcal{Z}|$), $b = \log_2 |\mathcal{E}|$ pre-bottleneck routing bits about an exogenous query $S$ ($(X, Y) \perp (S, E)$, zero empirical bits about $X$) scale the query-blind Compress-Then-Route capacity share linearly in $|\mathcal{E}| = 2^b$ via $P_{\mathrm{guess}}(S \mid E)$, alongside uncompressed blind-selector and static-slot clutter bounds.

Shared bibliography: [docs/references.bib](docs/references.bib).

---

## Author's Note

This repository grew out of intuitions about alignment and "AI" systems that kept surfacing during my work on [factoring-trust](https://github.com/Cyphrme/factoring-trust) and its follow-ups. It was not a planned project—I put it together after getting tired of arguing from intuition against the disconnect between public rhetoric around these systems and what computation actually does. Once formalized, *Grounding Necessity* turned out to be surprisingly elementary: well-established finite information theory assembled into one self-contained, machine-checked accounting, with `factoring-trust` supplementing the zero-error verification bridge rather than carrying the main bounds.

Finishing that first paper unlocked an expansion. Lingering intuitions from both *Grounding Necessity* and the underlying trust work—specifically why narrow human framing can routinely rescue a failing model without adding much raw empirical data—crystallized into *Routing Compression*, establishing a finite conservation law with concrete architectural boundaries, falsifiable predictions, and reproducible PyTorch validations. Together, the results are now developed to a point worth seriously considering for peer-reviewed publication.

---

## Key Takeaways (In Plain English)

Public debate around "AI" keeps swinging between two mirrors of the same false premise: labs promising that enough compute sealed inside a data center will bootstrap into autonomous "superintelligence," and policymakers reacting as if model weights are self-directed hazards that must be locked away from the public.

The Lean 4 libraries below prove elementary finite information bounds; taken together with the engineering and governance arguments built *on top of* those bounds ([Paper 1](grounding-necessity.pdf), Sections 3–5; [Paper 2](routing-compression.pdf), Sections 1 & 6), they draw four clear lines that public discourse routinely blurs:

- **Refining is not originating (Three-Source Accounting).** Every accurate answer a statistical model produces comes from at most three places: facts already in its training data and prompt, deductive reorganization of what those inputs already fix (solving a puzzle or finding a bug in code you handed it), or fresh evidence crossing an external channel (sensors, experiments, live tests, or a human). Scaling closed compute or running synthetic self-play loops can speed up refining dramatically, while originating zero new facts about the outside world.
- **Order matters across every bottleneck.** Whenever information passes through limited capacity (frozen weights, summaries, compressed context, or agent handoffs), compressing first and picking out what matters later dilutes unrelated local details. Knowing what you are looking for *before* compression multiplies how much of that same bottleneck lands on the right detail, without adding any raw data. Models handle shared patterns and general rules well; orthogonal local specifics still demand upfront human framing.
- **Checking syntax is not checking reality.** Even when a model gets a deductive task right, raw output is an unchecked voucher until verified. Pairing models with compilers, test suites, or proof checkers settles mechanical checking, while abstaining on ambiguity merely trades error for coverage without creating missing facts. Whether a formal specification matches your actual goal, whether the world changed since training, and whether a result makes sense to a human stay permanently outside pure syntax.
- **Real safety lives at interfaces and open verification, not sealed weights.** Information bounds govern passive estimation, not physical action: refining public knowledge can still lower real-world barriers, and a random coin flip wired to a launch switch needs zero information to cause damage. Security therefore belongs at capability-bearing interfaces (sandboxes, least privilege, generator–verifier separation, physical choke points such as synthesis screening) paired with **defeasible, open verification**: deterministic verification of concrete outputs, open weights for independent auditing and defensive parity, and auditable provenance wherever system-level alignment is claimed. Because frontier models refine humanity's collective public work rather than private magic from any single lab, concentrating opaque control or restricting open weights erodes the exact distributed routing and open scrutiny these tools depend on.

**In practice:** use learned transducers to accelerate your own thinking rather than replace it. Route before every lossy boundary, keep orthogonal local specifics modular instead of dumping bulk context, verify deductive work mechanically, harden live interfaces, and treat any alignment claim that cannot be independently tested as faith rather than engineering.

---

## What "Grounding" Means Here

In modern machine-learning marketing, "grounding" is often used loosely to mean bolting web search or retrieval onto a chatbot. Here the phrase **grounding necessity** carries an exact information-theoretic meaning—a quantitative form of the classical *symbol grounding* question of how internal representations connect to external reality:

- **Grounding** is empirical coupling to an unobserved reality $X$ across an external channel $E$ (sensors, experiments, reality-coupled verifiers, or live human contact) that supplies fresh signal beyond the closed inputs $Y$: $I(X; E \mid Y) > 0$.
- **Necessity** is the one-way logical direction of the theorem `grounding_necessity`: producing an output $Z$ with strictly more empirical signal about $X$ than $Y$ already held ($I(X; Z) > I(X; Y)$) *requires* an informative external channel ($I(X; E \mid Y) > 0$). Grounding is necessary for empirical gain, not automatically sufficient—an external signal still has to be interpreted and verified—but without it, closed computation originates zero new bits about $X$.

---

## Core Result

Let $X$ be an unobserved state of reality, $Y = (Y_{\text{train}}, Y_{\text{prompt}})$ the complete empirical input reaching a closed pipeline (pre-training corpora, post-training ratings and verifiable-reward answer keys, and the inference prompt—so learned parameters $W$, even under prompt-conditioned test-time updates, are a lossy compression of $Y$), $E$ an external grounding channel (human insight, sensors, experiments, or reality-coupled verifiers), and $Z$ the output.

Any closed computation—arbitrary architecture (transformer, diffusion, SSM, or JEPA), parameter count, test-time compute, or finite internal randomness satisfying $R \perp (X, Y)$ or conditional closure $I(X; R \mid Y) = 0$—reduces to a stochastic kernel $K(z \mid y)$ satisfying the Markov chain $X \to Y \to Z$ (`of_kernel_with_noise`, `of_kernel_with_cond_indep_noise`, `isMarkov_iff_exists_kernel`). No closed step can originate mutual information about $X$ beyond $Y$. Under $X \to (Y, E) \to Z$ (`P.IsMarkov`), any strict empirical gain must be paid nat-for-nat (equivalently, bit-for-bit after dividing by $\ln 2$) by $E$ (all Lean bounds below are stated in nats):

$$I(X; Z) - I(X; Y) \le I(X; E \mid Y) \le \ln |\mathcal{E}|,$$

and across $n$ adaptive action–observation rounds `(A₁, O₁, ..., Aₙ, Oₙ)` with closed outgoing actions (`IsAdaptiveLoop`), outgoing actions contribute $0$ nats and total empirical gain is bounded by action-conditioned directed information:

$$I(X; Z) - I(X; Y) \le \sum_{t=1}^n I(X; O_t \mid Y, T_{t-1}, A_t) \le n \ln |\omega|.$$

Across a finite-capacity bottleneck $Z \in \mathcal{Z}$ ($C = \ln |\mathcal{Z}|$) serving a bank of $k$ candidate targets $X = (X_1, \dots, X_k)$ indexed by an exogenous selector $S$ with pre-bottleneck routing clue $E \in \mathcal{E}$ ($|\mathcal{E}| = 2^b$, $(X, Y) \perp (S, E)$), *Routing Compression* (`Complementarity/`) proves the dual conservation law:

$$I(X_S; Z \mid S) \le \min\!\Big(C,\; P_{\mathrm{guess}}(S \mid E)\,\big(C + \mathrm{TC}(X)\big)\Big), \qquad P_{\mathrm{guess}}(S \mid E) \le |\mathcal{E}| \max_i P_S(i).$$

| Conservation Law | Paper & Library | What $E$ Carries | Return on $b = \log_2 \lvert\mathcal{E}\rvert$ Bits |
| :--- | :--- | :--- | :--- |
| **Additive Empirical Tollbooth** | *Grounding Necessity* (`Grounding/`) | Empirical signal about $X$ | At most $+b$ additive bits ($+b \ln 2$ nats) |
| **Multiplicative Routing Lever** | *Routing Compression* (`Complementarity/`) | Routing clue about $S$ ($(X, Y) \perp (S, E)$) | Linear in $\lvert\mathcal{E}\rvert = 2^b$ (up to $\times 2^b$ of CTR ceiling, saturating at $\min(H(X_S \mid S), C)$) |

This repository is the probabilistic, quantitative companion to [factoring-trust](https://github.com/Cyphrme/factoring-trust) (Tim DeHerrera & Zach Collier), whose determination face ($\mathsf{D}$) corresponds on finite, full-support spaces and `Bool`-valued claims to the zero-error limit $H(\varphi(R, X) \mid R) = 0$ (`Bridge.lean`).

---

## What Is Mechanized

All definitions live over `[Fintype α]` and `ℝ` (no `MeasureTheory`, no `Convex`, no `ENNReal`), verified in Lean `v4.29.1` with `warningAsError = true`, **zero `sorry`**, **zero custom axioms** (`propext`, `Classical.choice`, `Quot.sound` only), and **zero trust escapes**.

### Paper 1: `Grounding/` + `Audit.lean` (39 headline theorems, 349 declarations)

| Module | Headline Declarations | What It Proves |
| :--- | :--- | :--- |
| [Grounding/Defs.lean](Grounding/Defs.lean) | `FinDist`, `Kernel`, `IsMarkov`, `isMarkov_iff_exists_kernel`, `isMarkov_map`, `of_kernel_with_noise` | Finite probability spaces over $\mathbb{R}$, division-free Markov closure, equivalence with stochastic kernels, per-query localization to any deterministic target fact $\varphi(X, Y)$ and output extractor $\psi(Y, Z)$, and randomness factoring. |
| [Grounding/TVDpi.lean](Grounding/TVDpi.lean) | `tv_dpi`, `le_cam_coin_flip_ceiling`, `indistinguishable_ceiling`, `le_cam_minimax_error`, `synthetic_chain_tv_mono` | Zero-log contraction of total variation distance, Le Cam's balanced (50/50 prior) accuracy ceiling $\frac{1+\varepsilon}{2}$ and prior-free minimax error floor $\frac{1-\varepsilon}{2}$ for tests $t : \beta \to [0,1]$, and non-expansion along memoryless synthetic replacement chains. |
| [Grounding/InfoTheory.lean](Grounding/InfoTheory.lean) | `kl_nonneg`, `kl_eq_zero_iff`, `log_sum_ineq`, `kl_dpi`, `I_cond_eq_zero_iff_isMarkov` | Elementary finite Shannon theory in nats derived directly from $\ln t \le t - 1$: Gibbs' inequality and equality characterization (under `AbsCont`), Log-Sum inequality, KL-DPI, chain rules, and exact equivalence $I(X; Z \mid Y) = 0 \iff \text{IsMarkov}$. |
| [Grounding/GroundingBounds.lean](Grounding/GroundingBounds.lean) | `mi_dpi`, `cond_entropy_dpi`, `synthetic_augmentation_zero_gain`, `side_channel_conservation`, `grounding_necessity`, `channel_capacity_ceiling`, `action_observation_conservation`, `multi_round_action_observation_conservation`, `synthetic_chain_mi_mono`, `of_kernel_with_cond_indep_noise` | Mutual-information monotonicity (MI-DPI), zero gain from synthetic augmentation even when retaining $Y$ ($I(X; Y, Z) = I(X; Y)$), open-system side-channel budget, noiseless alphabet ceiling ($\ln \lvert\mathcal{E}\rvert$), 1-round and $n$-round adaptive action–observation bounds (outgoing actions add `0` nats; directed observation info $\le n \ln \lvert\omega\rvert$), MI non-expansion along memoryless synthetic replacement chains, and randomness factoring under conditional closure $I(X; R \mid Y) = 0$. |
| [Grounding/Fano.lean](Grounding/Fano.lean) | `fano_base`, `fano_ungrounded`, `fano_ungrounded_floor`, `fano_ungrounded_error_lb`, `fano_ungrounded_error_pos` | Fano's inequality in nats (tight form non-vacuous at $\lvert\alpha\rvert = 2$, relaxed explicit lower bound for $\lvert\alpha\rvert \ge 3$), proving $H(X \mid Y) > 0 \implies P_e > 0$ for exact 0–1 recovery. |
| [Grounding/Refinery.lean](Grounding/Refinery.lean) | `expectedLogLoss_ge_H_cond`, `log_loss_refinery_ceiling`, `SingleCoord`, `refinery_gain_witness` | Formalizes both halves of the **refinery law**: under `CoversSupport` ($P(x, z) > 0 \Rightarrow q(x \mid z) > 0$), expected log-loss is bounded below by $H(X \mid Y)$ and log-score gain over the true prior never exceeds $I(X; Y)$, while deterministic XOR refinement drops `SingleCoord` (one-coordinate) log-loss from $\ge \ln 2$ to $0$ at constant Shannon mutual information. |
| [Grounding/Bridge.lean](Grounding/Bridge.lean) | `H_cond_claim_eq_I_cond`, `H_cond_claim_eq_zero_iff_determinedOnSupport`, `H_cond_claim_eq_zero_iff_determined_of_fullSupport`, `undetermined_forces_error_floor`, `selective_error_abstain_tradeoff`, `undetermined_zero_error_forces_abstain` | Finite `Bool`-valued three-way equivalence $H(\varphi \mid R) = 0 \iff I(\varphi; X \mid R) = 0 \iff \text{DeterminedOnSupport}$ (and $\iff \text{Determined}$ under full support; finite case of `factoring-trust`, Paper 1, Prop. 4.6(1)), a uniform kernel-independent Bayes error floor whenever determination fails on support, and the selective-abstention extension proving abstaining trades error for coverage ($c \le \mathrm{Err}_{\text{commit}} + \tfrac{1}{2} P(\text{abstain})$) and zero committed error forces probability-1 abstention on every ambiguous record. |
| [Grounding/Boundaries.lean](Grounding/Boundaries.lean) | `deterministic_entailment_zero_bound`, `otp_synergy_counterexample` | Scope-honesty witnesses: when $X = g(Y)$ on support, $H(X \mid Y) = 0$ and $P_e(g) = 0$; a 1-bit One-Time Pad proves conditional closure ($I(X; E \mid Y) = 0$) is strictly stronger than marginal closure ($I(X; E) = 0$). |
| [Audit.lean](Audit.lean) | `#grounding_axiom_scan`, `#grounding_trust_escape_scan`, `#print axioms` | Scans all 349 `Grounding` declarations for foreign axioms, `sorryAx`, and kernel trust escapes (`axiom`, `opaque`, `partial`, `unsafe`, `@[extern]`, `@[implemented_by]`), and prints the axiom footprint of all 39 headline theorems. |

### Paper 2: `Complementarity/` + `AuditComplementarity.lean` (32 headline theorems, 197 declarations)

| Module | Headline Declarations | What It Proves |
| :--- | :--- | :--- |
| [Complementarity/TotalCorrelation.lean](Complementarity/TotalCorrelation.lean) | `TC`, `TC_cond`, `TC_eq_kl_prodMarginals`, `sum_I_eq`, `capacity_conservation`, `sum_H_cond_ge`, `exists_I_le_avg`, `exists_H_cond_pos_and_fano` | Watanabe's total-correlation decomposition $\sum_i I(X_i; Z) = I(X; Z) + \mathrm{TC}(X) - \mathrm{TC}(X \mid Z)$, multi-target capacity conservation, independent-target $1/k$ dilution, and independence-free capacity-overflow error floors. |
| [Complementarity/RoutingCapacity.lean](Complementarity/RoutingCapacity.lean) | `indep_pair_iff_indep_and_markov`, `pGuess`, `ctr_capacity_ceiling`, `routing_capacity_conservation`, `ctr_log_loss_floor`, `ctr_fano_floor`, `rtc_achievability`, `bucket_routing_tightness`, `non_commutation_gap`, `shared_latent_zero_breadth_penalty` | Query-blind independence factorization, non-uniform CTR ceilings and log-loss/Fano floors, the master $P_{\mathrm{guess}}(S \mid E)$ Multiplicative Routing Lever, $Z$-only RTC zero-error achievability, multi-slot $2^b$ bucket-routing tightness across both the ramp and saturation knee, parametric uniform separation, and the shared-latent $\mathrm{TC}(X)$ escape witness. |
| [Complementarity/RoutingFloor.lean](Complementarity/RoutingFloor.lean) | `CoordDistinguishable`, `blind_selector_zero_error_forces_H_S`, `blind_selector_insufficient_forces_error`, `ungrounded_active_target_collision_floor` | One-shot zero-error functional-coding floor forcing $H(E) \ge H(S)$ on $X_S$ alone even under lossless bulk $Y = X$, positive loss/error when $H(E) < H(S)$, and a Rényi collision-entropy floor on $H(X_S \mid Y)$. |
| [Complementarity/ClutterWitness.lean](Complementarity/ClutterWitness.lean) | `clutter_shannon_invariance`, `clutter_static_slot_budget_floor`, `clutter_routed_one_slot_zero_loss` | Parametric $N$-slot self-tagged clutter witness separating constant Shannon information ($I(V_S; Y) = \ln 2$, $I(V_S; E \mid Y) = 0$) from static $m$-slot log-loss $\ge (1 - m/N)\ln 2$ and $E$-routed $1$-slot zero loss. |
| [AuditComplementarity.lean](AuditComplementarity.lean) | `#complementarity_axiom_scan`, `#complementarity_trust_escape_scan`, `#print axioms` | Scans all 197 `Complementarity` declarations for foreign axioms, `sorryAx`, and kernel trust escapes, and prints the axiom footprint of all 32 headline theorems (`B1`–`B32`). |

---

## Scope Honesty: Formal Layer vs. Public Manuscripts

This repository enforces a strict separation between two layers across both papers:

1. **Formal layer (`Grounding/` + `Audit.lean` and `Complementarity/` + `AuditComplementarity.lean`):** proves finite passive observational information bounds over arbitrary closed channels (monotonicity under closed processing and open-channel budgets across 1 and $n$ adaptive rounds), deductive refinery limits, the zero-error and selective-abstention bridge to determination, multi-target capacity conservation, routing–compression non-commutation, blind-selector floors, and access-bounded clutter witnesses. Scope boundaries:
   - Bounds apply to engineered systems whose channel or finite-precision bottleneck structure is specified by construction—leaving an exhaustive model of the human mind open and making no attempt to define "intelligence."
   - Tool-using agents are not treated as closed; open channels are bounded quantitatively via $E$ and adaptive loops (`side_channel_conservation`, `multi_round_action_observation_conservation`).
   - Uncompressed $O(N_{\mathrm{seq}})$-memory self-attention escapes fixed-$C$ CTR dilution on single-hop lookup, and shared-rule tasks ($\mathrm{TC}(X) \gg 0$) escape breadth dilution (`shared_latent_zero_breadth_penalty`).
   - Computation can surface proofs, code exploits, or strategies already entailed by $Y$ (`deterministic_entailment_zero_bound`, `refinery_gain_witness`); neither library formalizes causal actuation or operator governance.
2. **Exposition and empirical layer ([grounding-necessity.pdf](grounding-necessity.pdf), [routing-compression.pdf](routing-compression.pdf), and [experiments/](experiments/README.md)):** translates the checked theorems into accessible technical prose and explicitly quarantines architectural mappings, falsifiable empirical predictions, multi-seed synthetic PyTorch validations of Paper 2's Predictions 1–3, alignment/governance arguments, and operational workflow guidance built *on top of* the formal boundary—linking every formal claim back to its exact audited Lean declaration (`A1`–`A39` and `B1`–`B32`).

---

## Verification & Build

### Verify the Lean 4 proofs and both audit gates

```bash
nix-shell lean.nix --run "lake exe cache get && lake build"
```

`lake exe cache get` fetches prebuilt Mathlib oleans on a fresh clone; `lake build` then builds `Grounding`, `Audit`, `Complementarity`, and `AuditComplementarity` with `warningAsError = true`. Passing verification prints clean standard axiom footprints (`[propext, Classical.choice, Quot.sound]`) across all 39 + 32 headline theorems and confirms all 349 + 197 declarations carry zero `sorry`s and zero trust escapes.

### Reproduce synthetic PyTorch validation (Paper 2, Section 6.2)

See [experiments/README.md](experiments/README.md) for the exact CPU `uv run` commands reproducing Experiments 1–3, running `experiments/verify_bounds.py`, and regenerating `docs/figs/fig-experiments.tex` from `experiments/results/exp{1,2,3}.json`.

### Render the papers (PDF and HTML)

```bash
nix-shell shell.nix --run "make pdf"     # Paper 1 -> grounding-necessity.pdf (Quarto)
nix-shell shell.nix --run "make paper2"  # Paper 2 -> routing-compression.pdf (TMLR LaTeX)
nix-shell shell.nix --run "make pdfs"    # Both PDFs
nix-shell shell.nix --run "make html"    # Paper 1 HTML
```

---

## Acknowledgments

Thanks to Ty Rauber for contributing the Lean 4 formalizations of conditional-independence randomness factoring (`of_kernel_with_cond_indep_noise`) and the selective-abstention bridge (`selective_error_abstain_tradeoff`, `undetermined_zero_error_forces_abstain`) in `Grounding/`.

---

## License

Apache License 2.0 — see [LICENSE](LICENSE).

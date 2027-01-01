# Grounding Necessity, Routing Compression & Witnessing Consensus

**Finite information-theoretic conservation bounds on closed, routed, and multi-agent statistical computation—machine-checked in Lean 4.**

> The Second Law of thermodynamics is to usable free energy as the Data Processing Inequality is to empirical signal.
>
> Modern statistical models are learned transducers operating as information refineries: they distill and reorganize structure already present in their inputs, while originating zero bits of unobserved empirical reality on their own. Across any finite-capacity bottleneck, selecting what matters and compressing what is known do not commute. Across multiple judges, scaling correlated copies or bare votes cannot manufacture independent evidence—only sound, checkable witnesses on an open shared record close the gap.

This repository contains a three-paper series and its independent, audit-gated Lean 4 libraries (built on one shared finite foundation: **124 audited theorems** across **904 declarations**):

1. **Paper 1 — *Grounding Necessity* ($1 \to 1$):** **[grounding-necessity.pdf](grounding-necessity.pdf)** (Quarto source: [docs/paper.qmd](docs/paper.qmd); Lean 4: `Grounding/` + [Audit.lean](Audit.lean), **39 headline theorems** [`A1`–`A39`], **349 declarations**). Establishes the **Additive Empirical Tollbooth**: closed computation originates zero new bits about unobserved reality $X$, and $b$ empirical bits across an external channel $E$ add at most $+b$ bits.
2. **Paper 2 — *Routing Compression* ($k \to 1$):** **[routing-compression.pdf](routing-compression.pdf)** (TMLR preprint LaTeX source: [docs/routing-compression.tex](docs/routing-compression.tex); Lean 4: `Complementarity/` + [AuditComplementarity.lean](AuditComplementarity.lean), **32 headline theorems** [`B1`–`B32`], **197 declarations**; multi-seed PyTorch validation: [experiments/](experiments/README.md)). Establishes the **Multiplicative Routing Lever**: under a finite bottleneck $Z \in \mathcal{Z}$ ($C = \ln |\mathcal{Z}|$), $b = \log_2 |\mathcal{E}|$ pre-bottleneck routing bits about an exogenous query $S$ ($(X, Y) \perp (S, E)$, zero empirical bits about $X$) scale the query-blind Compress-Then-Route capacity share linearly in $|\mathcal{E}| = 2^b$ via $P_{\mathrm{guess}}(S \mid E)$, alongside uncompressed blind-selector and static-slot clutter bounds.
3. **Paper 3 — *Witnessing Consensus* ($1 \to m \to 1$):** **[witnessing-consensus.pdf](witnessing-consensus.pdf)** (TMLR preprint LaTeX source: [docs/witnessing-consensus.tex](docs/witnessing-consensus.tex); Lean 4: `Aggregation/` + [AuditAggregation.lean](AuditAggregation.lean), **53 public theorems** across 30 family tags [`C1`–`C30`], **358 declarations**; multi-seed PyTorch validation: [experiments_paper3/](experiments_paper3/README.md)). Establishes **Voucher–Witness Aggregation Duality**, **Route-Then-Verify (RTV)**, **observer-relative defeasibility**, and finite-capacity delegation bounds: scaling judges behind a shared substrate $U$ or optimizing against a static proxy $X_{\mathrm{sim}}$ hits fixed ceilings while amplifying correlated error coupling as $\Omega(m)$; anonymous bare votes collapse to Le Cam and Sybil walls and any $\alpha > 0$ breaks open veto scaling, whereas sound witness gates ($\alpha = 0$ / $\beta = 0$) form clone-immune join-semilattices that stay decidable only when the shared record remains open to every affected observer.

Shared bibliography: [docs/references.bib](docs/references.bib).

---

## Author's Note

This repository grew out of intuitions about alignment and "AI" systems that kept surfacing during my work on [factoring-trust](https://github.com/Cyphrme/factoring-trust) and its follow-ups. It was not a planned project. I put it together after getting tired of arguing from intuition against the disconnect between public rhetoric around these systems and what computation actually does. Once formalized, *Grounding Necessity* turned out to be surprisingly elementary: well-established finite information theory assembled into one self-contained, machine-checked accounting, with `factoring-trust` supplementing the zero-error verification bridge rather than carrying the main bounds.

Finishing that first paper unlocked the rest of the sequence. Lingering intuitions from *Grounding Necessity* and the trust work—first why narrow human framing routinely rescues a failing model without adding much raw empirical data, and then why multi-agent debate, LLM-as-a-judge panels, and closed institutional safety assurances fail structurally—crystallized into *Routing Compression* and *Witnessing Consensus*. Taken together, the three papers close the elementary channel geometries ($1 \to 1$, $k \to 1$, and $1 \to m \to 1$) with explicit scope quarantines, falsifiable predictions, and reproducible CPU PyTorch validations.

---

## Key Takeaways (In Plain English)

Public debate around "AI" keeps swinging between two mirrors of the same false premise: labs promising that enough compute sealed inside a data center will bootstrap into autonomous "superintelligence," and policymakers reacting as if model weights are self-directed hazards that must be locked away from the public.

The Lean 4 libraries below prove elementary finite information bounds. Taken together with the engineering and governance arguments built *on top of* those bounds ([Paper 1](grounding-necessity.pdf), Sections 3–5; [Paper 2](routing-compression.pdf), Sections 1 & 6; [Paper 3](witnessing-consensus.pdf), Sections 1 & 7), they draw five clear lines that public discourse routinely blurs:

- **Refining is not originating (Three-Source Accounting).** Every accurate answer a statistical model produces comes from at most three places: facts already in its training data and prompt, deductive reorganization of what those inputs already fix (solving a puzzle or finding a bug in code you handed it), or fresh evidence crossing an external channel (sensors, experiments, live tests, or a human). Scaling closed compute or running synthetic self-play loops can speed up refining dramatically, while originating zero new facts about the outside world.
- **Order matters across every bottleneck.** Whenever information passes through limited capacity—frozen weights, summaries, compressed context, or a finite verification budget—compressing or checking blindly first dilutes unrelated local details. Routing *before* compression (`Route-Then-Compress`) or *before* verification (`Route-Then-Verify`) multiplies how much of that same finite budget lands on the right target, without adding any raw data. Models handle shared patterns and general rules well; orthogonal local specifics still demand upfront framing.
- **Correlated judges are not independent evidence.** Spinning up a committee of models trained on overlapping web corpora, debating copies of one model, or optimizing endlessly against a frozen reward model does not escape its shared-substrate or static-proxy ceiling. Naive pooling across correlated judges drives cross-entropy upward linearly in the committee size while pushing wrong-event confidence toward 1. Anonymous vote counting cannot tell grounded dissenters from noisy cranks or withstand forged Sybil copies, and any nonzero false-alarm rate drives open unilateral or fixed-threshold review straight into paralysis. Under open participation or duplication, only sound, independently checkable witnesses ($\alpha = 0$ / $\beta = 0$) compose without amplifying noise or clones.
- **Defeasibility depends on who holds the record.** Even when a model gets a deductive task right, raw output is an unchecked voucher until verified. Pairing models with compilers, miters, or proof checkers settles mechanical checking, while abstaining on ambiguity trades error for coverage without creating missing facts. Whether a formal specification matches reality remains open, and withholding record projections needed to test a safety claim turns an empirical hypothesis into an unchallengeable institutional voucher. Closing the channel cuts both ways: an organization that seals off external scrutiny stays blind to external failures its internal tests never see.
- **Real safety lives at interfaces, delegation topology, and open verification, not sealed weights.** Information bounds govern passive estimation, not physical action: refining public knowledge can still lower real-world barriers, and a random coin flip wired to a launch switch needs zero information to cause damage. Security belongs at capability-bearing interfaces (sandboxes, least privilege, generator–verifier separation, physical choke points such as synthesis screening) paired with delegated local decision rights on independent local context (avoiding $O(1/m)$ non-delegated central-hub dilution) and **defeasible, open verification**: deterministic verification of concrete outputs, open weights for independent auditing and defensive parity, and open, claim-sufficient shared records wherever safety or alignment is claimed.

Put plainly, the verifiable operational structure of defeasible alignment reduces to the disciplined practice of open empirical science—now backed by machine-checked information conservation and trust-factorization theorems rather than institutional sentiment. **In practice:** use learned transducers to accelerate your own thinking rather than replace it. Route before every lossy or verification-limited boundary, decorrelate sources instead of polling copies of the same substrate, aggregate checkable witnesses rather than bare votes, keep independent local decisions delegated, harden live interfaces, and treat any alignment claim that outside observers cannot test as faith rather than engineering.

---

## What "Grounding" Means Here

In machine-learning marketing, "grounding" often means bolting web search or retrieval onto a chatbot. Here **grounding necessity** carries an exact information-theoretic meaning, giving a quantitative form to the classical *symbol grounding* problem:

- **Grounding** is empirical coupling to an unobserved reality $X$ across an external channel $E$ (sensors, experiments, reality-coupled verifiers, or live human contact) that supplies fresh signal beyond the closed inputs $Y$: $I(X; E \mid Y) > 0$.
- **Necessity** is the one-way logical direction of `grounding_necessity`: producing an output $Z$ with strictly more empirical signal about $X$ than $Y$ already held ($`I(X; Z) > I(X; Y)`$) *requires* an informative external channel ($I(X; E \mid Y) > 0$). Grounding is necessary for empirical gain, not automatically sufficient—an external signal still has to be interpreted and verified—but without it, closed computation originates zero new bits about $X$.

---

## Core Results

Let $X$ be an unobserved state of reality, $Y = (Y_{\text{train}}, Y_{\text{prompt}})$ the complete empirical input reaching a closed pipeline (pre-training corpora, post-training ratings and verifiable-reward answer keys, and the inference prompt, so learned parameters $W$ are a lossy compression of $Y$), $E$ an external grounding or routing channel, $R$ a shared public record, and $Z$ the output. All Lean bounds below are stated in nats (divide by $\ln 2$ for bits).

1. **Paper 1 (*Grounding Necessity*, $1 \to 1$):** Any closed computation with arbitrary architecture, parameter count, test-time compute, or internal randomness satisfying $I(X; R \mid Y) = 0$ reduces to a Markov chain $X \to Y \to Z$ (`of_kernel_with_cond_indep_noise`, `isMarkov_iff_exists_kernel`). Under $X \to (Y, E) \to Z$, empirical gain obeys the **Additive Empirical Tollbooth** (and its $n$-round adaptive loop form):

   $$I(X; Z) - I(X; Y) \le I(X; E \mid Y) \le \ln |\mathcal{E}|, \qquad I(X; Z) - I(X; Y) \le \sum_{t=1}^n I(X; O_t \mid Y, T_{t-1}, A_t) \le n \ln |\omega|.$$

2. **Paper 2 (*Routing Compression*, $k \to 1$):** Across a finite-capacity bottleneck $Z \in \mathcal{Z}$ ($C = \ln |\mathcal{Z}|$) serving $k$ candidate targets $X = (X_1, \dots, X_k)$ indexed by an exogenous selector $S$ with pre-bottleneck routing clue $E \in \mathcal{E}$ ($|\mathcal{E}| = 2^b$, $`(X, Y) \perp (S, E)`$), the **Multiplicative Routing Lever** bounds active-target recovery:

   $$I(X_S; Z \mid S) \le \min\Big(C, P_{\mathrm{guess}}(S \mid E)\big(C + \mathrm{TC}(X)\big)\Big), \qquad P_{\mathrm{guess}}(S \mid E) \le |\mathcal{E}| \max_i P_S(i).$$

3. **Paper 3 (*Witnessing Consensus*, $1 \to m \to 1$):** For $m$ judges $Z = (Z_1, \dots, Z_m)$ behind a shared upstream substrate $U$ ($X - (R, U) - Z$) or an $n$-round proxy loop isolated inside $(Y, X_{\mathrm{sim}})$, joint signal saturates while conditional error coupling and naive-pooling cross-entropy diverge linearly in $m$:

   $$I(X; Z \mid R) \le I(X; U \mid R), \qquad I(X_{\mathrm{real}}; T_n \mid Y) \le I(X_{\mathrm{real}}; X_{\mathrm{sim}} \mid Y), \qquad \mathrm{TC}(Z \mid R, X) = \Omega(m).$$

   Anonymous bare-vote rules $A : \mathrm{Bool}^n \to \Delta(\mathrm{Bool})$ factor through the Hamming count (`C11`) and obey Le Cam indistinguishability $`(A P_1)(\mathrm{false}) + (A P_2)(\mathrm{true}) \ge 1 - D_{\mathrm{TV}}(P_1^{\#}, P_2^{\#})`$ (`C12`) and Sybil collapse (`C13b`). Sound witness gates ($\alpha = 0$ / $\beta = 0$) form clone-immune join-semilattices (`C19a`–`C20`), suffer $r/K$ unrouted flooding (`C26b`) rescued up to $`\min(1, r\,P_{\mathrm{guess}}(S \mid E))`$ by noisy pre-verification routing (`C26a`), lose exact determination under record coarsening $H(\varphi \mid R_{\mathrm{pub}}) - H(\varphi \mid R_{\mathrm{int}}) = I(\varphi; R_{\mathrm{int}} \mid R_{\mathrm{pub}})$ (`C17c`–`C17d`), and require local delegation to escape $O(1/m)$ central-hub dilution on orthogonal local tasks (`C27`–`C28`).

| Paper & Library | Geometry | Conservation Law | Core Operational Consequence |
| :--- | :--- | :--- | :--- |
| **Paper 1:** *Grounding Necessity* (`Grounding/`, `A1`–`A39`) | Sequential ($1 \to 1$) | **Additive Empirical Tollbooth** | Closed computation refines inputs only; $b$ external bits add at most $+b$ bits. |
| **Paper 2:** *Routing Compression* (`Complementarity/`, `B1`–`B32`) | Fan-in ($k \to 1$) | **Multiplicative Routing Lever** | $b$ pre-bottleneck routing bits scale query-blind CTR share up to $\times 2^b$ via $P_{\mathrm{guess}}(S \mid E)$. |
| **Paper 3:** *Witnessing Consensus* (`Aggregation/`, `C1`–`C30`) | Fan-out / aggregation ($1 \to m \to 1$) | **Voucher–Witness Duality, RTV & Observer-Relative Defeasibility** | Correlated judges/proxies saturate and miscalibrate as $\Omega(m)$; only routed sound witnesses on open shared records and delegated local tasks converge. |

This repository is the probabilistic, quantitative companion to [factoring-trust](https://github.com/Cyphrme/factoring-trust) (Tim DeHerrera & Zach Collier), whose determination ($\mathsf{D}$), certifiability ($\mathsf{C}$), and monotonicity ($\mathsf{M}$) factorization connects directly to Paper 1's finite zero-error limit $H(\varphi(R, X) \mid R) = 0$ (`Bridge.lean`) and Paper 3's sound witness gates and observer-relative defeasibility (`WitnessSemilattice.lean`).

---

## What Is Mechanized

All definitions live over `[Fintype α]` and `ℝ` (no `MeasureTheory`, no `Convex`, no `ENNReal`), verified in Lean `v4.29.1` with `warningAsError = true`, **zero `sorry`**, **zero custom axioms** (`propext`, `Classical.choice`, `Quot.sound` only), and **zero trust escapes**.

### Paper 1: `Grounding/` + `Audit.lean` (39 headline theorems, 349 declarations)

| Module | Headline Declarations | What It Proves |
| :--- | :--- | :--- |
| [Grounding/Defs.lean](Grounding/Defs.lean) | `FinDist`, `Kernel`, `IsMarkov`, `isMarkov_iff_exists_kernel`, `isMarkov_map`, `of_kernel_with_noise` | Finite probability spaces over $\mathbb{R}$, division-free Markov closure, equivalence with stochastic kernels, per-query localization to any deterministic target fact $\varphi(X, Y)$ and output extractor $\psi(Y, Z)$, and randomness factoring. |
| [Grounding/TVDpi.lean](Grounding/TVDpi.lean) | `tv_dpi`, `le_cam_coin_flip_ceiling`, `indistinguishable_ceiling`, `le_cam_minimax_error`, `synthetic_chain_tv_mono` | Zero-log contraction of total variation distance, Le Cam's balanced (50/50 prior) accuracy ceiling $\frac{1+\varepsilon}{2}$ and prior-free minimax error floor $\frac{1-\varepsilon}{2}$ for tests $t : \beta \to [0,1]$, and non-expansion along memoryless synthetic replacement chains. |
| [Grounding/InfoTheory.lean](Grounding/InfoTheory.lean) | `kl_nonneg`, `kl_eq_zero_iff`, `log_sum_ineq`, `kl_dpi`, `I_cond_eq_zero_iff_isMarkov` | Elementary finite Shannon theory in nats derived directly from $\ln t \le t - 1$: Gibbs' inequality and equality characterization (under `AbsCont`), Log-Sum inequality, KL-DPI, chain rules, and exact equivalence $I(X; Z \mid Y) = 0 \iff \text{IsMarkov}$. |
| [Grounding/GroundingBounds.lean](Grounding/GroundingBounds.lean) | `mi_dpi`, `cond_entropy_dpi`, `synthetic_augmentation_zero_gain`, `side_channel_conservation`, `grounding_necessity`, `channel_capacity_ceiling`, `action_observation_conservation`, `multi_round_action_observation_conservation`, `synthetic_chain_mi_mono`, `of_kernel_with_cond_indep_noise` | Mutual-information monotonicity (MI-DPI), zero gain from synthetic augmentation even when retaining $Y$ ($`I(X; Y, Z) = I(X; Y)`$), open-system side-channel budget, noiseless alphabet ceiling ($\ln \lvert\mathcal{E}\rvert$), 1-round and $n$-round adaptive action–observation bounds (outgoing actions add `0` nats; directed observation info $\le n \ln \lvert\omega\rvert$), MI non-expansion along memoryless synthetic replacement chains, and randomness factoring under conditional closure $I(X; R \mid Y) = 0$. |
| [Grounding/Fano.lean](Grounding/Fano.lean) | `fano_base`, `fano_ungrounded`, `fano_ungrounded_floor`, `fano_ungrounded_error_lb`, `fano_ungrounded_error_pos` | Fano's inequality in nats (tight form non-vacuous at $\lvert\alpha\rvert = 2$, relaxed explicit lower bound for $\lvert\alpha\rvert \ge 3$), proving $H(X \mid Y) > 0 \implies P_e > 0$ for exact 0–1 recovery. |
| [Grounding/Refinery.lean](Grounding/Refinery.lean) | `expectedLogLoss_ge_H_cond`, `log_loss_refinery_ceiling`, `SingleCoord`, `refinery_gain_witness` | Formalizes both halves of the refinery law: under `CoversSupport` ($P(x, z) > 0 \Rightarrow q(x \mid z) > 0$), expected log-loss is bounded below by $H(X \mid Y)$ and log-score gain over the true prior never exceeds $I(X; Y)$, while deterministic XOR refinement drops `SingleCoord` log-loss from $\ge \ln 2$ to $0$ at constant Shannon mutual information. |
| [Grounding/Bridge.lean](Grounding/Bridge.lean) | `H_cond_claim_eq_I_cond`, `H_cond_claim_eq_zero_iff_determinedOnSupport`, `H_cond_claim_eq_zero_iff_determined_of_fullSupport`, `undetermined_forces_error_floor`, `selective_error_abstain_tradeoff`, `undetermined_zero_error_forces_abstain` | Finite `Bool`-valued three-way equivalence $H(\varphi \mid R) = 0 \iff I(\varphi; X \mid R) = 0 \iff \text{DeterminedOnSupport}$ (and $\iff \text{Determined}$ under full support; finite case of `factoring-trust`, Paper 1, Prop. 4.7(1)), a uniform kernel-independent Bayes error floor whenever determination fails on support, and the selective-abstention extension proving abstaining trades error for coverage ($`c \le \mathrm{Err}_{\text{commit}} + \tfrac{1}{2} P(\text{abstain})`$) and zero committed error forces probability-1 abstention on every ambiguous record. |
| [Grounding/Boundaries.lean](Grounding/Boundaries.lean) | `deterministic_entailment_zero_bound`, `otp_synergy_counterexample` | Scope-honesty witnesses: when $X = g(Y)$ on support, $H(X \mid Y) = 0$ and $P_e(g) = 0$; a 1-bit One-Time Pad proves conditional closure ($I(X; E \mid Y) = 0$) is strictly stronger than marginal closure ($I(X; E) = 0$). |
| [Audit.lean](Audit.lean) | `#grounding_axiom_scan`, `#grounding_trust_escape_scan`, `#print axioms` | Scans all 349 `Grounding` declarations for foreign axioms, `sorryAx`, and kernel trust escapes (`axiom`, `opaque`, `partial`, `unsafe`, `@[extern]`, `@[implemented_by]`), and prints the axiom footprint of all 39 headline theorems (`A1`–`A39`). |

### Paper 2: `Complementarity/` + `AuditComplementarity.lean` (32 headline theorems, 197 declarations)

| Module | Headline Declarations | What It Proves |
| :--- | :--- | :--- |
| [Complementarity/TotalCorrelation.lean](Complementarity/TotalCorrelation.lean) | `TC`, `TC_cond`, `TC_eq_kl_prodMarginals`, `sum_I_eq`, `capacity_conservation`, `sum_H_cond_ge`, `exists_I_le_avg`, `exists_H_cond_pos_and_fano` | Watanabe's total-correlation decomposition $\sum_i I(X_i; Z) = I(X; Z) + \mathrm{TC}(X) - \mathrm{TC}(X \mid Z)$, multi-target capacity conservation, independent-target $1/k$ dilution, and independence-free capacity-overflow error floors. |
| [Complementarity/RoutingCapacity.lean](Complementarity/RoutingCapacity.lean) | `indep_pair_iff_indep_and_markov`, `pGuess`, `ctr_capacity_ceiling`, `routing_capacity_conservation`, `ctr_log_loss_floor`, `ctr_fano_floor`, `rtc_achievability`, `bucket_routing_tightness`, `non_commutation_gap`, `shared_latent_zero_breadth_penalty` | Query-blind independence factorization, non-uniform CTR ceilings and log-loss/Fano floors, the master $P_{\mathrm{guess}}(S \mid E)$ Multiplicative Routing Lever, $Z$-only RTC zero-error achievability, multi-slot $2^b$ bucket-routing tightness across both the ramp and saturation knee, parametric uniform separation, and the shared-latent $\mathrm{TC}(X)$ escape witness. |
| [Complementarity/RoutingFloor.lean](Complementarity/RoutingFloor.lean) | `CoordDistinguishable`, `blind_selector_zero_error_forces_H_S`, `blind_selector_insufficient_forces_error`, `ungrounded_active_target_collision_floor` | One-shot zero-error functional-coding floor forcing $H(E) \ge H(S)$ on $X_S$ alone even under lossless bulk $Y = X$, positive loss/error when $H(E) < H(S)$, and a Rényi collision-entropy floor on $H(X_S \mid Y)$. |
| [Complementarity/ClutterWitness.lean](Complementarity/ClutterWitness.lean) | `clutter_shannon_invariance`, `clutter_static_slot_budget_floor`, `clutter_routed_one_slot_zero_loss` | Parametric $N$-slot self-tagged clutter witness separating constant Shannon information ($I(V_S; Y) = \ln 2$, $I(V_S; E \mid Y) = 0$) from static $m$-slot log-loss $\ge (1 - m/N)\ln 2$ and $E$-routed $1$-slot zero loss. |
| [AuditComplementarity.lean](AuditComplementarity.lean) | `#complementarity_axiom_scan`, `#complementarity_trust_escape_scan`, `#print axioms` | Scans all 197 `Complementarity` declarations for foreign axioms, `sorryAx`, and kernel trust escapes, and prints the axiom footprint of all 32 headline theorems (`B1`–`B32`). |

### Paper 3: `Aggregation/` + `AuditAggregation.lean` (53 public theorems, 358 declarations)

| Module | Public Declarations | What It Proves |
| :--- | :--- | :--- |
| [Aggregation/DualConservation.lean](Aggregation/DualConservation.lean) | `conditional_watanabe_eq`, `dual_watanabe_eq`, `fanin_fanout_conservation`, `substrate_signal_ceiling`, `upstream_pipeline_monoculture`, `substrate_error_coupling_eq`, `substrate_coupling_linear_growth`, `naive_pooling_excess_log_loss_eq`, `convergence_trap_noisy_draws`, `convergence_trap_log_loss_divergence`, `proxy_simulator_saturation`, `refinery_vs_substrate_separation_witness` | Conditional and dual Watanabe decompositions unifying fan-in and fan-out (`C1`–`C3`), shared-substrate and single-teacher monoculture ceilings (`C4`–`C5b`), linear $\Omega(m)$ conditional error coupling and naive-pooling cross-entropy divergence (`C6a`–`C8b`), uniform-in-$`n`$ static proxy RLVR saturation (`C9`), and intra- vs. multi-substrate refinement separation (`C10`). |
| [Aggregation/VoucherImpossibility.lean](Aggregation/VoucherImpossibility.lean) | `permInvariant_iff_factors_through_count`, `anonymous_bare_vote_impossibility`, `epistemic_sybil_threshold_dilemma`, `sybil_injection_trips_count_quorum`, `tv_eq_one_sub_sum_min`, `shared_blind_spot_consensus_floor`, `Pe_mixKernel_linear`, `unverified_mixing_degradation_witness` | Exact Hamming-count factorization of anonymous bare-vote rules (`C11`), Le Cam indistinguishability (`C12`), deterministic orbit constancy and adversarial Sybil quorum takeover (`C13`–`C13b`), shared blind-spot minimax error floor (`C14`), and unverified kernel-mixing degradation (`C15a`–`C15`). |
| [Aggregation/WitnessSemilattice.lean](Aggregation/WitnessSemilattice.lean) | `isSoundRefuter_iff_certifier_not`, `soundWitness_implies_determined_on_fiber`, `ambiguous_fiber_blocks_both_closed_gates`, `twoSided_soundGate_zero_selectiveErr`, `twoSided_soundGate_abstention_bridge`, `record_coarsening_determination_loss`, `observer_relative_defeasibility_witness`, `soundWitness_monotone_under_extension`, `provisional_unrefuted_nonmonotone_witness`, `joinWitnessOn_image_invariance`, `joinWitness_clone_invariance`, `joinWitnessOn_zero_false_alarm`, `routed_sound_join_safety_and_detection`, `joinRefute_exponential_defect_suppression`, `shared_substrate_challenger_floor`, `noisy_veto_risk_eq`, `veto_zero_error_iff_sound`, `unsound_veto_floor_and_paralysis`, `quorum_veto_risk_eq`, `fixed_quorum_unsound_veto_paralysis`, `proportional_quorum_risk_tendsto_zero`, `unsound_veto_threshold_and_turning_point`, `route_then_verify_asymmetry`, `verifier_budget_flooding_floor`, `bucket_triage_dominance_witness`, `routed_bucket_sound_witness_dominance` | One-sided sound witness gates, fiber determination, two-sided zero-error abstention bridge (`C16`–`C17b`), exact coarsening sufficiency gap and bilateral silo blindness (`C17c`–`C17d`), witness monotonicity vs. provisional survival non-monotonicity (`C18a`–`C18b`), idempotent clone-immune join-semilattices (`C19a`–`C21b`), exact noisy veto and $k$-of-$`d`$ quorum paralysis phase boundary (`C22`–`C25`), and Route-Then-Verify triage ceilings and witnesses (`C26a`–`C26d`). |
| [Aggregation/TopologyBounds.lean](Aggregation/TopologyBounds.lean) | `non_delegated_hub_dilution`, `sharded_local_protocol_dominance_witness`, `coupled_joint_action_local_floor`, `budget_split_concentration_witness` | Finite-capacity $O(1/m)$ non-delegated hub dilution (`C27`), 3-arm delegation-vs.-ownership separation witness (`C28`), coupled global-action local floor (`C29`), and uncoded single-shot budget-split concentration (`C30`). |
| [AuditAggregation.lean](AuditAggregation.lean) | `#aggregation_axiom_scan`, `#aggregation_trust_escape_scan`, `#print axioms` | Scans all 358 `Aggregation` declarations for foreign axioms, `sorryAx`, and kernel trust escapes, and prints the axiom footprint of all 53 public theorems (`C1`–`C30`). |

---

## Scope Honesty: Formal Layer vs. Public Manuscripts

This repository enforces a strict separation between two layers across all three papers:

1. **Formal layer (`Grounding/`, `Complementarity/`, `Aggregation/`, and the three `Audit*.lean` gates):** proves finite passive observational information bounds over closed and routed channels, deductive refinery limits, zero-error and selective-abstention bridges to determination, multi-target capacity conservation, routing–compression non-commutation, blind-selector floors, access-bounded clutter witnesses, multi-agent substrate correlation and static-proxy ceilings, bare-vote impossibility, sound witness join-semilattices, observer-relative defeasibility, Route-Then-Verify bounds, and delegation-topology limits. Scope boundaries:
   - Bounds apply to engineered systems whose channel or finite-precision bottleneck structure is specified by construction, leaving an exhaustive model of the human mind open and making no attempt to define "intelligence."
   - Tool-using agents are not treated as closed; open channels are bounded quantitatively via $E$ and adaptive loops (`side_channel_conservation`, `multi_round_action_observation_conservation`).
   - Uncompressed $O(N_{\mathrm{seq}})$-memory self-attention escapes fixed-$`C`$ CTR dilution on single-hop lookup, and shared-rule tasks ($\mathrm{TC}(X) \gg 0$) escape breadth dilution (`shared_latent_zero_breadth_penalty`).
   - Computation can surface proofs, code exploits, or strategies already entailed by $Y$ (`deterministic_entailment_zero_bound`, `refinery_gain_witness`).
   - Corporate ownership, strategic incentives and rivalrous verifier commons, normative value selection (Hume's seed), dual-use disclosure policy, intra-substrate persona heuristics, adaptive/collusive Byzantine equivocation beyond static joint laws and bare-vote Sybils, and causal actuation lie outside finite information theory and are quarantined explicitly in Paper 3, Section 7.3.
2. **Exposition and empirical layer ([grounding-necessity.pdf](grounding-necessity.pdf), [routing-compression.pdf](routing-compression.pdf), [witnessing-consensus.pdf](witnessing-consensus.pdf), [experiments/](experiments/README.md), and [experiments_paper3/](experiments_paper3/README.md)):** translates the checked theorems into accessible technical prose and explicitly demarcates architectural mappings, falsifiable predictions, multi-seed CPU PyTorch validations (Paper 2 Predictions 1–3 and Paper 3 Predictions 1–4), case studies, and governance arguments built *on top of* the formal boundary—linking every formal claim back to its exact audited Lean declaration (`A1`–`A39`, `B1`–`B32`, `C1`–`C30`), with all 228 claim blocks across the three manuscripts audited to zero unbacked assertions (Paper 3, Appendix A).

---

## Verification & Build

### Verify all Lean 4 proofs and audit gates

```bash
nix-shell lean.nix --run "lake exe cache get && lake build"
```

`lake exe cache get` fetches prebuilt Mathlib oleans on a fresh clone; `lake build` builds `Grounding`, `Audit`, `Complementarity`, `AuditComplementarity`, `Aggregation`, and `AuditAggregation` with `warningAsError = true`. Passing verification prints clean standard axiom footprints (`[propext, Classical.choice, Quot.sound]`) across all `39 + 32 + 53 = 124` audited theorems and confirms all `349 + 197 + 358 = 904` declarations carry zero `sorry`s and zero trust escapes.

### Reproduce CPU PyTorch validations (Paper 2 and Paper 3)

- **Paper 2 (Section 6.2):** See [experiments/README.md](experiments/README.md) for the exact CPU `uv run` commands reproducing Experiments 1–3, running `experiments/verify_bounds.py`, and regenerating `docs/figs/fig-experiments.tex`.
- **Paper 3 (Section 6.2):** See [experiments_paper3/README.md](experiments_paper3/README.md) for the exact CPU `uv run` commands reproducing Experiments 1–3 (~121 s total across 5 seeds), running `experiments_paper3/verify_bounds.py` (230 audited cells), and regenerating `docs/figs/fig-paper3-experiments.tex`.

### Render the papers (PDF and HTML)

```bash
nix-shell shell.nix --run "make pdf"     # Paper 1 -> grounding-necessity.pdf (Quarto)
nix-shell shell.nix --run "make paper2"  # Paper 2 -> routing-compression.pdf (TMLR LaTeX)
nix-shell shell.nix --run "make paper3"  # Paper 3 -> witnessing-consensus.pdf (TMLR LaTeX)
nix-shell shell.nix --run "make pdfs"    # All three PDFs
nix-shell shell.nix --run "make html"    # Paper 1 HTML
```

---

## Acknowledgments

Thanks to Ty Rauber for contributing the Lean 4 formalizations of conditional-independence randomness factoring (`of_kernel_with_cond_indep_noise`) and the selective-abstention bridge (`selective_error_abstain_tradeoff`, `undetermined_zero_error_forces_abstain`) in `Grounding/`.

---

## License

Apache License 2.0 — see [LICENSE](LICENSE).

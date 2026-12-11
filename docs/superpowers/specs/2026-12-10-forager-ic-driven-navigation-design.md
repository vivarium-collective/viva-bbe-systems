# Forager: initial-condition-driven, navigation-robust action switching

**Date:** 2026-12-10
**Investigation:** action-switching (Agmon & Beer 2014)
**Status:** design — awaiting approval

## Intent / why

The evolved M2 forager currently survives a *fixed* battery of 16 environments
but its behaviour does not robustly depend on where it starts or how hungry it
starts. On trickier / unseen layouts it degenerates to a near-cyclic orbit or
behaves arbitrarily. We want the agent's behaviour to be a genuine **function of
its initial conditions** — initial placement and initial per-nutrient hunger must
drive *which* resource it approaches and *when* — so that it **survives when the
resources sit in different, trickier positions that force real navigation**, and
it does so by **engaging both motors under control** (differential steering that
tracks the target), not a fixed loop and not noise.

This is the scientific point of the investigation (the paper's "action switching"
is state-dependent, not a hard-wired cycle). Making it true requires changing how
the agent is **evolved and evaluated**, not the controller architecture.

## Goals

- The agent survives a **held-out** battery of trickier layouts it never trained
  on (generalization, not memorization).
- Behaviour is **placement-driven**: on layouts requiring a genuine turn-and-
  approach (resources at different distances/bearings), the path is goal-directed
  toward the needed resource, not a fixed-radius circle.
- Behaviour is **hunger-driven**: same placement + different initial hunger
  produces a different, *correct* first target (go to the low nutrient's resource).
- **Both motors under control**: the left/right motor differential tracks the
  bearing error to the target; motor outputs are not near-constant; the body does
  not solve the task by a constant-torque orbit.

## Non-goals / anti-goals

- **Non-goal:** changing the morphology. Keep **M2** (front-only chemosensors →
  must navigate by temporal sensing) as the target. If M2 provably cannot learn
  robust navigation, falling back to **M1** (side sensors) is an honest *finding*,
  not the default.
- **Non-goal:** hand-authoring or hand-tuning a genome. The agent must be evolved.
- **Anti-goal:** a fitness so shaped that it yields a controller which games the
  proxy (looks like it navigates) but does not actually survive the held-out
  battery. The held-out *survival* number is the real bar; shaping only densifies
  the learning signal and is annealed away.
- **Anti-goal:** any fabricated or overclaimed result. The current "reproduced"
  verdict is re-opened and re-earned against the new agent.

## Constraints

- CTRNN-only genome (tau/theta/weights); body/sensor params are fixed by
  morphology. (Evolving body params is explicitly out of scope here.)
- Within a generation, every genome must be scored on the **same** sampled
  configs (fair comparison); configs are resampled **between** generations.
- Fitness eval is serial Python and heavy; a full re-evolve needs parallelism
  (Ray on the mini) or a reduced budget.
- Faithfulness note: the shaped path is a deliberate, openly-reported choice
  (the current driver already uses `balance_weight=0.6`).

## Approaches considered

- **A — resample + hold-out, pure survival.** Faithful, least gameable, but the
  survival signal is flat for non-navigators → slow / may stall.
- **B — resample + navigation-shaped fitness, annealed + hold-out. (CHOSEN)**
  Dense, directly rewards navigation *and* two-motor control, avoids the stall;
  cost is shaping that must be reported and annealed.
- **C — difficulty curriculum.** Robust but the most moving parts / slowest to
  build.

**Chosen: B**, folding in C's progressive hardening of the sampling distribution
and A's fixed held-out test. The user is outcome-focused and B is the only option
that rewards exactly the two asks (survive trickier layouts *and* both motors
under control).

## The how (what B builds)

1. **Resampled, harder training distribution.** Replace fixed-bank training with
   a `sample_configs(rng, n, difficulty)` generator producing trickier layouts:
   wider and more varied separations, resources at *asymmetric* distances/bearings
   from the start (so a centered circle can't thread both), start pose that forces
   turning, broadened initial-hunger range, asymmetric + mid-trial-swapped drain.
   One fresh sample per generation, shared across the population; average over
   `K` configs per genome to control variance. *Builder default:* `K=12`.

2. **Fixed held-out battery.** A separate seed, same (or harder) distribution,
   never used in training. Scores only the reported champion → the robustness
   number.

3. **Navigation-shaped fitness** (`longevity_fitness` extended; all weights
   reported):
   - base: `survival / max_steps`
   - balance: time-averaged min nutrient (existing `balance_weight`)
   - **approach**: reward reducing distance to the *currently-low* nutrient's
     resource (goal-directed signal), from `path` + `levels_hist` + centers.
   - **control / anti-circle**: with `record=True`, reward positive correlation
     between the sign of torque `(o_right − o_left)` and the sign of the bearing
     error to the needed resource (turn-toward-target), and penalize near-constant
     motor outputs (a constant-torque circler scores ~0 on this term).
   - **anneal**: shaping weights start high and decay toward (survival + balance)
     by late generations, so the champion is selected on the real objective.
   *Builder defaults (tunable by the spike):* approach_w 0.3→0, control_w 0.3→0
   over the run; balance_w 0.6 held.

4. **Compute.** Parallelize per-genome fitness. Spike on the laptop at small
   budget to confirm the fitness shapes navigation; full re-evolve on the mini via
   Ray (`feedback_mini_ray_parallel_sweeps`). *Proposed full budget:* pop ~100,
   gens ~150, `K=12`, `max_steps≈2000`.

5. **Validation diagnostics** (new, reusable): held-out survival vs. the current
   seed; path goal-directedness / circularity; torque↔bearing-error correlation
   and motor-output variance (the "both motors under control" check); and an
   **IC-sweep** — fix placement, vary initial hunger, confirm the first-approached
   resource flips correctly.

## Left to the builder

- Exact shaping formulas, weights, and anneal schedule (spike-tuned).
- `sample_configs` distribution parameters and the difficulty ramp.
- Held-out size `N` and the acceptance thresholds (see open decisions).
- Ray wiring for parallel fitness on the mini.

## Scope / knock-on (expected, not a problem)

- Re-evolving replaces `data/genomes/action_switching_M2.npz` (+ checkpoints).
- The investigation's **"reproduced" verdict re-opens**; the three studies
  (`as-forage-and-survival`, `as-switching-dynamics`, `as-morphology-comparison`)
  regrade against the new agent; forager figures regenerate.
- `tests/test_forager_seed.py` pins the old seed's per-config survival → updates.
- Reusable infra (new fitness/eval/diagnostics) ships via **feature PRs to main**;
  the investigation branch consumes it and hosts the studies/findings
  (per `AGENTS.md`).

## Spike findings (2026-12-11) — recipe finalized

Four throwaway spikes de-risked the approach and corrected it:

- **Baseline measured:** the committed M2 seed survives only part of a *non-circle-
  able* held-out battery, ignores initial hunger (first-target flip = 0.50 =
  chance), and runs near-constant motors (var ≈ 0.008) — the degenerate cycle.
- **Task must be feasible AND non-circle-able.** A mid-trial **drain swap** +
  far resources + asymmetric high drain makes a fixed orbit starve (circler
  2/16) while a perfect navigator survives (oracle 16/16). Over-harsh tuning is
  *infeasible* (oracle < 16/16) — avoid it. Gentle regimes are circle-able
  (circler 15–16/16) — useless. Target the "moderate" band.
- **M2 is capable.** Behaviour-cloning an M2-observable reactive navigator into
  the CTRNN (BC via CMA on open-loop action MSE) gives a navigating **seed**;
  a gentle→hard **curriculum** CMA-ES run then reaches 9–12/16 on the hard
  held-out (oracle ceiling 16/16). So keep M2; no M1 fallback needed.
- **Survival alone is not enough.** A survival-only champion still ignored hunger
  (flip 0.50) and re-collapsed its motors (var 0.003). Adding a **paired-hunger
  objective** (same placement, A-starved vs B-starved → reward going to the LOW
  resource first) made the champion hunger-driven (0.875 on the paired test) and
  re-engaged the motors (var 0.023) — with no separate gameable term, because
  the objective demands *different* correct behaviour per starting state.
- **Resample everything.** A *fixed* paired battery got memorized (0.875 on it,
  but poor on an independent diagnostic). The paired placements must be
  **resampled per generation**, exactly like the survival configs.
- **Champion extraction:** under a curriculum the global best-ever is an
  easy-phase specialist. Take the best of the **final-phase candidates re-scored
  on a fixed hard validation battery.**
- **Optimizer:** CMA-ES (in normalized [0,1] space) >> the crude truncation GA.

**Finalized recipe:** clone-seed (M2 reactive navigator → BC) → gentle→hard
curriculum → fitness = survival + 0.6·balance + 1.0·(**resampled**) paired-hunger
→ corrected champion extraction → validate on independent held-out diagnostics.
**Compute:** 16-core laptop multiprocessing (`fork`), not the mini — the spikes
show the budget fits locally; revisit the mini only if a larger run is needed.

## Open decisions (yours)

1. **Compute:** OK to run the full re-evolve on the **mini via Ray**, with a quick
   laptop spike first? (Alternative: keep it all on the laptop at a smaller
   budget — simpler, slower, fewer generations.)
2. **Acceptance bar:** what counts as success? *Proposed:* champion survives
   ≥ 14/16 **held-out** trickier layouts, passes the navigation + both-motor
   diagnostics, and the IC-sweep flips the first target correctly ≥ 80% of the
   time. Adjust to taste.

## Paper-grounded revision (2026-12-11)

Re-reading `references/AgmonBeer2014.pdf` reframed both the fitness and the
morphology question, and corrected an over-engineering in the recipe above.

**Fitness — the paper uses pure longevity over a LONG horizon.** §2.2: each agent
is run for up to **5000 steps**; *"if it survives this long it must have approached
and eaten each resource multiple times and is therefore assumed to have
successfully solved the task."* The hunger-driven back-and-forth is not a separate
objective — it is **forced by long-horizon survival**: a two-nutrient metabolism
cannot be kept alive for 5000 steps without repeatedly returning to whichever
resource is low. The earlier short-horizon (1200-step) run let agents "choose
correctly once, then die" and bank hunger points without surviving, which produced
a survival-vs-choice tradeoff (champion: hunger-flip 0.58 ✓ but hard survival 2/16,
worse than baseline). That tradeoff was largely an artifact of the short horizon +
hunger-heavy weighting.

**Revised recipe (supersedes the "finalized recipe" above):**
- **Horizon 5000** (paper value) — makes `survival/MAX_STEPS` the dominant,
  un-gameable term; longevity itself forces the switching.
- **Multi-difficulty battery per generation:** every genome scored each generation
  on a *resampled* battery spanning difficulties 0.2→1.0 together (not a
  curriculum ramp), so it is selected for robustness across the whole range.
- **Fitness dominated by survival**, with only a small `balance` (0.2) + resampled
  `paired-hunger` (0.3) nudge — these cannot outweigh survival, so they bias
  toward clean hunger-driven choice without trading survival away.
- BC clone-seed, CMA-ES, champion = best late-generation candidate re-scored on a
  fixed held-out **mixed-difficulty** battery — unchanged.
- At the 5000-step horizon the committed seed survives **0/16 on hard** (0.188):
  it was never a real long-horizon forager; the short trial masked that.

**Morphology (Fig. 2, §3) — answer to "look at the paper's morphology":** the
three morphologies map exactly onto the workspace's M1/M2/M3. Peak fitness is
near-equal (M1 0.85, M2 0.83, M3 0.85 — *"no morphology is intrinsically more
limited"*), but **evolvability differs**: success ratios M1 0.34, M2 0.24, M3 0.24.
**The deep dynamical analysis in §4 — the rich action-switching limit-cycle
structure — is done on a Morphology 1 agent.** M1 (two side stalks → spatial
comparison) is the paper's showcase and is easier to evolve. M2 (one front stalk →
temporal integration) reaches the same peak but is harder. So M2 remains a valid,
harder target; **M1 is the morphology to use if we want the paper's "interesting
patterns" most readily**, and is the natural fallback if long-horizon M2 stalls.

**Acceptance bar (revised for the 5000-step horizon):** the binary "≥14/16 alive"
bar does not fit a horizon where even gentle tops out ~8/16 and hard ~0/16.
Instead: champion's **mean survival fraction** on a held-out mixed-difficulty
battery clearly beats baseline and approaches the paper's competence band
(≥0.44 = two metabolism cycles; aspire toward ~0.83), **with** hunger-driven
behaviour (hunger-flip and paired-hunger > 0.5) and engaged motors.

## Key negative result: a CTRNN cannot clone a reactive controller (2026-12-11)

After switching to M1, the hand-coded tropotaxis expert survives **16/16** on the
hardest configs — the task is solvable and the morphology is right. But **every
imitation method failed to transfer it to the CTRNN**:

| method | action-MSE | closed-loop hard survival |
|---|---|---|
| CMA behaviour cloning | 0.077 | 0/16 |
| CMA-BC + DAgger (5 rounds) | 0.07→0.29 | 0/10 flat |
| gradient BC (exact BPTT, Adam) | 0.026 | 0/16 |
| gradient BC + DAgger (6 rounds) | 0.026→0.15 | 0/12 flat |

The gradient was verified exact (max error 3.6e-10 vs finite differences), so this
is not an optimizer bug. The cause is **architectural**: the CTRNN's time
constants are tau in [1,10] with dt=0.01, so it settles over ~100-1000 steps — a
*slow integrator*. The reactive expert turns on the *instantaneous* left-right
sensor difference. A slow integrator structurally cannot reproduce an
instantaneous sensorimotor map: its output lags ~100 steps, by which time the
agent has moved ~25 units and missed the resource. On-policy MSE *rises* under
DAgger because the CTRNN physically cannot produce the fast recovery actions the
expert prescribes.

This is exactly why Agmon & Beer **evolved** CTRNNs instead of designing them: the
paper's foragers do not do reactive tropotaxis — they exploit the slow dynamics as
a feature ("tight coils -> bigger loops" eating, limit-cycle sweeps). A CTRNN must
evolve its OWN dynamical foraging strategy; it cannot clone a reactive one. The BC
seed was therefore not just unhelpful but actively mis-pointed evolution at a
policy the architecture can't express.

**Consequence — abandon imitation; use the paper's method:** pure-longevity
evolution from RANDOM init, large population, MULTIPLE restarts (the paper's M1
success ratio was 0.34, so most random seeds fail — it needed ~50 runs). The
earlier evolve runs were single, pop-100, and BC-seeded: underpowered and
mis-seeded. `forager_bc.py` (exact-gradient CTRNN behaviour cloning) is kept as a
verified, reusable tool — it may fit a *dynamical* target later — but it is not the
path for this task.

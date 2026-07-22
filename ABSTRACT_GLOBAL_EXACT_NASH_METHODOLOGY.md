# ABSTRACT_GLOBAL_EXACT_NASH_METHODOLOGY

## Object
- Starting point: the real Case 1 / Case 2 multi-plant CTDE environments reconstructed from the notebook runtime and the provided data roots.
- Target object: a finite-state, finite-action, finite-support discounted stochastic game on which a global exact Nash equilibrium can be certified.

## Abstraction Layers
1. State abstraction.
   Each concrete simulator state is projected into one of four macro states: `stable`, `due`, `pressure`, `critical`.
   The classifier uses only real environment variables already present in the runtime: minimum HI, request flags, backlog total, maintenance-budget usage, and failure/down indicators.
2. Action abstraction.
   Each agent has two macro actions: `wait` and `service`.
   `wait` grounds to raw action `0`.
   `service` grounds to the strongest currently valid maintenance action on the weakest component according to the real environment's valid-action mask and raw action decoder.
3. Shock abstraction.
   The continuous normal draws are replaced by a three-point finite support: `low`, `mid`, `high` with exact probabilities `1/4`, `1/2`, `1/4`.
   The same regime parameter shifts both local customer demand and degradation-noise draws as `mean + z * std`, preserving the original code's scale parameters while making the support finite.
4. Prototype-state construction.
   Each reachable abstract state is represented by a concrete replay trace from the audited initial state.
   Transition queries are answered by replaying the trace in a fresh real environment instance, then applying one grounded macro action and one finite shock.

## Exact Global Solver
- Discount factor: `beta = 99/100`.
- The abstract game is a finite discounted stochastic game with rational transition probabilities and rationalized one-step rewards.
- We enumerate every pure stationary policy for every player.
- For each stationary policy profile, we solve the exact discounted value system `(I - beta P_sigma) V_i = r_i_sigma` with symbolic rational linear algebra.
- A profile is certified as an exact pure stationary Nash equilibrium iff no unilateral deviation to any other pure stationary policy improves that player's exact discounted value.

## Boundary
- The resulting Nash equilibrium is global and exact for the abstract stochastic game defined above.
- It is not a certificate for the original continuous-state stochastic game before abstraction.

# Mandatory research-engine contract

Read ENGINE_V3.md before changing research code.

- New directional research must enter through `run_engine.py --config ...`
  or `research.general.run_engine`. Never add a strategy-specific runner
  that reproduces or omits shared research stages.
- Strategy plugins declare their causal signal/observation implementation,
  parameter axes, refinement coordinate mapping, representation candidates,
  constraints and, when needed, actual execution details. Horizons, clock
  units, inference and walk-forward scheduling are protocol inputs.
- The orchestrator owns the mandatory sequence: development prefix, discovery
  sampling/observations (including optional pre-inference, duration-only
  horizon calibration on the discovery prefix), broad joint test, automatically frozen local
  refinement, embargoed chronological confirmation, confirmed plateau
  midpoints, correlation grouping, cost-aware weight training, chronological
  evaluation and prior-only paired weight-policy validation. No coarse
  candidate may bypass confirmation. No eligible signal means cash; missing
  data/model means an explicit non-testable/blocked status.
- Never alter significance gates, splits, parameter geometry, target horizon,
  clock definitions, costs or selection rules in response to results without
  obtaining the user's explicit agreement and recording the change. Explain
  changes openly; do not imply that a changed method was the original method.
- For market-time research, advance in observed native-row sequence; no
  calendar-time endpoint lookup or fabricated bars. Retain UTC timestamps for
  cutoff, actual session restrictions and execution accounting.
- The final holdout is reserved. No parameter discovery, refinement, weighting,
  model tuning, or exploratory reruns on it. Do not silently change its cutoff.
- The inverse Donchian is exploratory because its direction was selected
  after viewing development results. Never describe its development
  confirmation as independent validation.
- Never price futures P&L using adjusted research closes. Explicit executable
  instrument, costs, multipliers, capital, margin, and rollover data are
  required; do not infer NQ-to-MNQ execution or fabricate missing quotes.
- Preserve superseded runners, modules and documentation in Git history, not
  in the active source tree. Do not recreate parallel research pipelines.
- Runtime instrumentation must not change numerical results or research gates.
  Profile before optimizing; never reduce the hypothesis family or bootstrap
  draws merely to shorten a run.
- Add integration tests for new routes. Run the existing suite plus the new
  tests; distinguish synthetic verification from actual-market validation.

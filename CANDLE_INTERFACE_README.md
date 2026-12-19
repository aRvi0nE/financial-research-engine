# Strategy-owned sampling frequencies (one-time engine update)

For the existing WSL project, extract this ZIP into the project root (where
`run_engine.py` lives). It contains nine replacement Python files and this
README. Commit or save your current local edits before replacing files.
It includes no data files, and does not modify existing result directories.

Do not apply the earlier hand-edited CLI proposal. If you already added
`--candle-set` to run_engine.py, remove that flag, its frequency reassignment,
and its special-case guard; the original run_engine.py works unchanged.

## Configure the experiment

Edit only `strategies/definitions.py`. The expanded set is configured by default:

    DONCHIAN_FREQUENCIES = ORIGINAL_FREQUENCIES + LARGE_FREQUENCIES

Run, with the original project virtual environment active:

    python run_engine.py --stage development

Then set:

    DONCHIAN_FREQUENCIES = LARGE_FREQUENCIES

and repeat exactly the same command. Separate cache directories are generated
automatically because the frequencies are included in the fingerprint. Do not
pass --reuse-legacy for either new experiment.

To restore the original frequencies, use ORIGINAL_FREQUENCIES alone.
The older degrading Donchian definition retains its original frequencies.

## Generalized interface

A strategy supplies its own frequencies as a tuple of fixed-duration strings,
its forecast function and parameter sweeps, and (optionally) a callable
`parameter_allowed(representation, parameter)` enforcing meaningful combinations.
Pass frequencies explicitly in any new StrategySpec. The engine is not aware
of any Donchian-specific rule and does not require modification to change
either the frequencies or lookbacks. The standalone sampling module retains
its default frequencies for older callers, but the general engine always
passes the strategy's frequencies explicitly.

Donchian's predicate requires lookback duration >= three nominal reference
periods; this is a chosen constraint, not a significance threshold.
Activity bars target the reference cadence but have irregular lengths.
An all-missing forecast is untestable and no longer removes every event.
Remaining comparisons share common event dates. Ineligible pairs remain in
the results with INELIGIBLE_PARAMETER status. Statistical settings remain
identical; all eligible nonconstant comparisons are tested together within
each run. These two development experiments are exploratory comparisons,
not independently confirmed discoveries.

The sampling module supports UTC-day divisors and whole-day multiples.
Time bars are epoch-aligned and incomplete terminal bars are omitted.
Activity-bar thresholds still use prior 30 complete UTC days: count a
nonempty reference bin on its closing day, including multi-day bins.
The old intraday bin-count convention is preserved.

No backtests run during preparation. The code has been statically checked
for Python syntax and reviewed against the saved generalized engine, but not
runtime-tested. No old results are overwritten or considered new validation.

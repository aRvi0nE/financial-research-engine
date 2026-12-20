"""Original, unmodified close-only Donchian strategy on the original frequencies."""
from dataclasses import replace
from strategies.definitions import donchian_spec, ORIGINAL_FREQUENCIES


def strategy():
    return replace(donchian_spec(),name="donchian_nq_quote_supported",
                   frequencies=ORIGINAL_FREQUENCIES)

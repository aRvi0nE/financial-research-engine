"""Edit these three inputs, then run: python main.py"""
from research.engine import run_research
from strategies.donchian import donchian_signal, LOOKBACKS

DATA = "BTCUSDT_1m.csv"
STRATEGY = donchian_signal
PARAMETERS = LOOKBACKS

if __name__ == "__main__":
    run_research(DATA, STRATEGY, PARAMETERS)

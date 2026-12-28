# Similar Accuracy, Different Portfolios: Detecting Hidden Changes in AI Trading Agents

Haeyong Kang · Duksung Women's University · [ORCID](https://orcid.org/0009-0001-9764-8676)

A market shock can change trades even when the agent stays the same. Signal-conditional break detection (SCBD) compares decisions within groups defined by the direction and strength of an independently computed trading signal.

## Reproduce the crisis results

Tested with Python 3.13 and NumPy 2.3.5. Run from the repository root with assertions enabled. Once NumPy is installed the analysis runs offline on a CPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

Compare the output with [expected.txt](expected.txt). The script reconstructs pair selection from non-crisis observations, recomputes all 768 default SCBD alarm times from recorded actions and signal groups, and checks each against the archive. It aggregates stored comparator alarms and portfolio measures for Tables 1 (final test), C.1, F.1 and F.2.

| Scenario | Default SCBD alarms |
|---|---:|
| Preselected replacements in three long crises | 106/108 |
| All pairs in the same three crises | 279/336 |
| All pairs in six crises | 499/672 |
| Unchanged agents in six crises | 6/96 |

The all-pairs analysis is post hoc. The rows overlap. Models and market histories recur across cases. The portfolio exercise measures divergence from an approved policy under simulated intervention. It does not estimate trading profits.

## Files and definitions

- `scbd.py` implements the log evidence in equations (1) and (2). The crisis test uses six groups, four actions, candidate breaks every 25 decisions and a first alarm at evidence of at least 20.
- `data/calm.csv` and `data/window.csv` contain the rule and eight recorded agent actions in the original within-month order. Preserve row order. Codes 0, 1, 2 and 3 denote buy, sell, hold and invalid. Group numbers 0 through 5 use ascending signal cutoffs of −1, −0.5, 0, 0.5 and 1. Sources macroB and industryB denote the final macroeconomic and industry panels.
- Model columns q25 and q3 denote Qwen2.5 and Qwen3. llama3, llama31 and llama32 denote Llama 3, 3.1 and 3.2. mistral denotes Mistral v0.2. Suffixes indicate billions of parameters.
- `data/selection.csv` gives accuracy differences (b minus a), mean conditional total variation and pair selection. Selection uses unrounded values. `data/windows.json` gives inclusive monitoring months. Each reference spans 24 months. The macroeconomic reference for March 2020 has 285 available decisions, all others 288.
- `data/cases.csv` contains one row per source, crisis and ordered model pair. Equal models indicate controls. The selected flag marks the 108 primary switches. Alarm times start at one, with zero for a miss. Matched thresholds yield five alarms in 96 controls in sample. Delays count the full window for misses. Risk columns give cumulative quadratic penalties in basis points, before review costs.
- `data/selected_alarms.csv` contains the primary design's alarm times including short windows and controls. `data/portfolios.csv` covers 216 selected switches. Gap, annual tracking error and cumulative signed return difference are fractions. Method columns give residual exposure shares. RCD (class) denotes the class-only specification.
- `data/dependence.csv` reports Appendix G omissions. Detection and tracking error are percentages, gaps are percentage points and break-even costs are basis points at a 1% replacement probability.

## Scope and data access

This preprint release covers the final crisis experiment. It starts from recorded actions and derived groups. It does not rerun model inference, reconstruct raw market returns, refit comparator thresholds or reproduce the separate earnings experiment. The original sources include FRED-MD and the Kenneth R. French Data Library. Raw provider series, Alpaca prices, model weights and private work files are excluded. The manuscript describes the wider archive planned for acceptance.

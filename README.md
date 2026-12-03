# Explain My Data

A lightweight CSV dataset analyzer that automatically detects patterns, generates insights, and creates visualizations. **No ML or LLMs** — all analysis is statistical, and conclusions are generated from deterministic templates.

Zero tokens, zero cost.

## What It Does

Given a CSV file, the pipeline:

1. **Profiles the dataset** — identifies column roles: numeric, categorical, boolean, date, and identifier.

2. **Detects data quality issues** — missing values, duplicates, invalid values, outliers (IQR), and failed type conversions.

3. **Analyzes relationships** — numeric ↔ numeric (Pearson/Spearman), categorical ↔ numeric (group separation), and categorical ↔ categorical (chi-squared + Cramér's V).

4. **Describes distributions** — histograms (Freedman–Diaconis), skewness, kurtosis, top-5% concentration, and modality.

5. **Finds patterns** — groups with substantially different means (≥1σ), column-level outliers, constant columns, and dominant aggregates.

6. **Generates insights** in English, backed by numerical evidence: R² for correlations; extreme-value ratios and sample sizes for group differences; five-number summaries for skewed distributions; prominent combinations for categorical associations; and "Related:" cross-links between insight cards that share a strong relationship. It also produces a **narrative executive summary**, with dataset context and one statement per insight family, referencing the corresponding insight cards. A per-family budget keeps the report focused rather than turning it into an overwhelming collection of cards.

7. **Generates comparative insights using explicit rules**, including group rankings by total with volume-versus-value comparisons, driver decomposition (does volume or value explain the result?), consistency across metrics ("the same group leads on two measures"), categorical distributions without a dominant value, and null findings (nearly identical binary proportions, weak correlations, and independent pairs), with exact numerical evidence in each message.

8. **Automatically generates visualizations** — scatter plots with trend lines, sorted bar charts, sampled box plots, histograms, and contingency heatmaps.

## Installation

### Desktop app

Installers for Linux, Windows, and macOS are published in [GitHub Releases](https://github.com/hadron-lhc/explain-my-data/releases).
Choose the latest release, then download the installer for your operating system:

| Operating system | File to download | Installation |
| --- | --- | --- |
| Ubuntu/Debian, 64-bit | `.deb` | Open the downloaded file with the software installer, or run `sudo apt install ./<file>.deb` from its download folder. |
| Windows, 64-bit | `.exe` | Run the installer and follow its steps. If WebView2 is missing, the installer may need internet access to download it. |
| macOS | `.dmg` | Open the disk image and drag Explain My Data to Applications. If macOS warns that the app is from an unidentified developer, Control-click it, choose **Open**, then confirm. |

After installation, open **Explain My Data**, then drop a CSV file into the window or choose it from the file picker. Analysis runs locally; Python does not need to be installed, and the CSV is not uploaded. The current Linux package supports 64-bit Ubuntu/Debian. Check the release assets for the macOS architecture that is available.

Download the installer asset (`.deb`, `.exe`, or `.dmg`), not GitHub's **Source code** ZIP or tarball; those contain the project files and are not installers. If a release has no installer assets yet, its packaging workflow may still be running or may have failed. See [`docs/DESKTOP_APP.md`](docs/DESKTOP_APP.md) for build details and platform requirements.

### CLI and development

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync
```

## Usage

### CLI

```bash
uv run python -m src.analyze data/messy_sales.csv
```

Prints the dataset profile, quality report, descriptive statistics, distributions, relationships, analysis candidates, insights, and executive summary.

### Tests and Linting

```bash
uv run pytest -q
uv run ruff check .
```

## Threshold Configuration

All analysis thresholds — including relationship-selection percentiles, IQR multipliers, chart-sampling limits, and executive-summary size — are centralized in `src/config.py` and imported by the relevant modules.

## Project Structure

```text
src/
  analyze.py                 CLI
  analysis.py                Pipeline orchestrator
  profiling.py               Column roles and profiling
  quality.py                 Column-level quality issues
  statistics.py              Descriptive statistics
  distributions.py           Histograms and univariate distributions
  relationships.py           Numeric-numeric, categorical-numeric, categorical-categorical
  aggregations.py             Group-level metrics
  patterns.py                 Group differences and outliers
  planner.py                  What to analyze and how to visualize it
  insights.py                 Insight templates and executive summary
  comparative_insights.py     Rankings, drivers, and null findings
  curation.py                 Insight deduplication and caps (one finding = one card)
  temporal.py                 Trends, seasonality, gaps, regimes, extremes
  visualizations.py           Chart builders
  reporting.py                HTML reports with embedded Plotly charts
  cleaning.py                 Data-cleaning transformations
  preparation.py              Analysis preparation
  config.py                   Centralized thresholds
  utils_stats.py              Shared IQR utilities
desktop/                       Tauri desktop app and local analysis service
tests/                         386 tests
docs/ROADMAP.md                Full specification
docs/PLAN_V2.md                Completed improvement plan
docs/PLAN_V3.md                Ongoing insight-quality improvement plan
```

## Design Principles

- **No ML/LLMs** — only classical statistics and explicit rules.
- **Lightweight dependencies** — pandas, NumPy, SciPy, Plotly, and FastAPI.
- **Deterministic** — the same data produces the same insights, with fixed `random_state` values for sampling.
- **Non-destructive cleaning** — cleaning operations return copies rather than modifying the original data.

## Status

**V2 is complete**, covering the analysis pipeline, comparative insights, insight curation, temporal analysis, and ML-based recommendations. **V3 is in progress**, focusing on folding redundant findings (equivalent and derived relationships), suppressing trivial results, contextual validity (missingness and practical significance), per-family insight budgets, a narrative executive summary, and richer insight cards (R², extreme-value ratios, five-number summaries, and cross-links).

The project currently has **386 tests passing and a clean Ruff lint check**.

Relationship selection includes explicit overrides — a minimum threshold for strong pairs (≥0.9) and top-N selection for otherwise underrepresented columns. This addresses a limitation where relying exclusively on the 75th percentile could exclude well-established relationships in datasets with redundant columns.

These changes were validated against a local QA playground (`explain-my-data-qa`) containing 16 classic and synthetic datasets with known ground truth. Validation results: **100/100 required findings detected, 59/59 claims validated, and 100% measured precision**.

See [`docs/PLAN_V3.md`](docs/PLAN_V3.md) for the ongoing insight-quality improvements, [`docs/PLAN_V2.md`](docs/PLAN_V2.md) for the completed improvements, and [`docs/ROADMAP.md`](docs/ROADMAP.md) for the long-term vision.

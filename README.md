# Auto-Detecting Synthetic Data Generator

Upload a CSV or JSON file and get a new dataset that follows the same statistical patterns as the original, with no coding needed. The tool detects each column's type, learns its distribution, generates new rows, and compares synthetic against real data.

Developed by Robel | The Brite Group | (c) 2026 | Version 1.1

---

## Features

- **Automatic column type detection:** continuous numeric, discrete numeric, categorical, boolean, datetime, email and phone.
- **Distribution matching:** continuous columns are modeled with a Gaussian Mixture Model (GMM), a blend of bell curves that copies multi-hump shapes.
- **Quality Dashboard:** real vs synthetic statistics, density curves and box plots per column.
- **Statistical Comparison:** summary table of means and standard deviations, plus category frequencies.
- **Download Results:** export the synthetic dataset.
- **Performance Benchmarks:** time generation at 1,000 up to 1,000,000 rows.
- **Reproducible:** a random seed gives the same output for the same input.

## Files

| File | Purpose |
| --- | --- |
| `synthetic_data_app.py` | Streamlit app (the five tabs) |
| `AUTO_DETECTING_SYNTHETIC_DATA_GENERATOR_ENHANCED.py` | Core engine: type detection, GMM fitting, generation |
| `requirements.txt` | Pinned dependencies |

## Requirements

- Python **3.11 or 3.12**. Python 3.13 is not supported yet because the pinned numpy 1.26 has no 3.13 build.
- Git

## Setup

Windows (PowerShell):

```
git clone https://github.com/RobelTafese/synthetic-data-generator-ui.git
cd synthetic-data-generator-ui
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m streamlit run synthetic_data_app.py
```

macOS / Linux:

```
git clone https://github.com/RobelTafese/synthetic-data-generator-ui.git
cd synthetic-data-generator-ui
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m streamlit run synthetic_data_app.py
```

Then open http://localhost:8501.

Use `python -m streamlit` rather than plain `streamlit`: on many machines the `streamlit` command is not on the PATH.

## Using the app

1. **Upload & Generate:** upload a file, set the number of rows and the seed, then click Generate Synthetic Data.
2. **Quality Dashboard:** pick columns to compare real vs synthetic.
3. **Statistical Comparison:** check every column in one table.
4. **Download Results:** preview and export the synthetic data.
5. **Performance Benchmarks:** choose row sizes and click Run Benchmark.

Advanced options:

| Setting | Default | Meaning |
| --- | --- | --- |
| Maximum GMM Components | 3 (1 to 10) | How many bell curves may be blended per number column |
| Discrete Detection Threshold | 0.05 (0.01 to 0.20) | Number columns with fewer distinct values than this share of the rows are treated as categories |
| Use Reference Tables | off | Placeholder for future work |

## Data safety

- Never commit real or sensitive data (including any Census data) to this repo.
- Use fictional or synthetic sample files only. Put them in a `sample_data/` folder; the `.gitignore` allows CSVs there and blocks them everywhere else.
- Text columns such as Name reuse real values from the input, so drop identifying columns before uploading real data.

## Known issues and limitations

1. **Row order:** continuous columns are sampled from the mixture model without shuffling, so synthetic rows come out grouped by mixture component. This creates false correlations between pay columns. Fix: shuffle the rows (or each column's samples) after sampling.
2. **Columns are generated independently,** so relationships between columns are not preserved (for example, a job title can appear with an unrelated department).
3. **Missing values are not reproduced:** a column that is mostly blank in the input comes out fully populated.
4. **Values can fall outside the real range,** because the clip range has a 10% buffer. Pay columns can show negative values.
5. **Text columns reuse real values** from the input (see Data safety).

## Contributing

1. Work on a branch or in your own fork. Do not commit directly to `main`.
   ```
   git checkout -b feature/short-description
   ```
2. Test locally with a fictional sample file and the Performance Benchmarks tab.
3. Open a pull request into `main`.
4. Robel or Sunny reviews and merges it.

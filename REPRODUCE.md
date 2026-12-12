# Reproduce the Purušhaddum case file

## Check the printed numbers

From the repository root, use Python 3.10 or later. These commands work offline with the standard library.

```sh
python3 check_results.py --days 7 8
python3 -B text-audit/verify.py
python3 -B text-audit/benchmark.py
```

The first command checks the 15 town-level records against [the reference summary](aggregate.json), computes paired gains, checks the criteria for a successful model change, and runs four hypothetical travel comparisons. The second and third check the masking logic and recompute extraction metrics from paired aggregate counts. See [the text audit](text-audit/) for limits on independent verification of passage labels.

## Rebuild from the original data

Use Python 3.12, a C++17 compiler available as `c++`, and several GB of free temporary space. The joint graph alone uses about 512 MB on disk. The reference environment was macOS on Apple silicon. The C++ kernel is compiled locally during testing. No GPU, paid inference, database or credentials are needed for the geographic analysis.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B reproduce.py verify
```

Get the original version 1.0 ZIP named `LostCities_Replication_Package.zip` from [Barjamovic, Chaney, Coşar and Hortaçsu at Harvard Dataverse](https://doi.org/10.7910/DVN/P81WBZ). Use the deposited file itself, since the enclosing bulk download and a locally re-zipped copy have different checksums. The reader checks the archive MD5 (`db5d14a4ffd1e2b9448a694f3b7a87c2`) and a SHA-256 digest over 790 selected files. Keep inputs outside this checkout. Set the path below for your download.

```sh
archive="$HOME/Downloads/LostCities_Replication_Package.zip"
python -B reproduce.py audit --archive "$archive" --output audit.json
python -B reproduce.py all --archive "$archive" --workers 3 --output rerun.json
```

Use a new output name for each run. The driver refuses to overwrite an existing file. It builds inputs and numerical caches in a temporary workspace, checks the results there and exports aggregate fields. Running individual modules outside the driver can leave intermediate data in the source tree.

- `verify` runs data-independent checks and checks the shape of the reference results. It skips tests that need source inputs.
- `audit` adds archive preparation, historical replay, neighborhood estimators, radius calibration and the itinerary audit. Look for 405 raw counts, 391 after excluding towns with no inbound trade and 380 after the last exclusion. There are 600 ordered pairs among 25 retained towns.
- `models` adds the controlled terrain comparisons, proposed journey tests and two joint grid runs, with different optimization budgets.
- `all` also performs the continuous refits and historical compatibility searches. The historical reconstruction uses information from the deposited solutions. The fresh refit estimates the distance effect after removing each held-out location. The worker count affects the continuous searches.

## Optional sources

To include the December network comparison, save [the study's pinned data.py](https://github.com/alpersen-bilkent/LostCities_Replication_Package/blob/9a57c5289edd20d4b70a7f6991b68ac2d64be308/src/data.py) as raw bytes. The driver verifies the SHA-256 digest and reads literals from its syntax tree without executing the downloaded file. This substitutes the matrix in the terrain estimator. It does not train the authors’ neural network.

For the document and spelling sensitivity analysis, use the [Deep Past Initiative](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/data) data and [Old Assyrian snapshot](https://doi.org/10.5281/zenodo.3909515). Follow the source terms. Inside a separate input folder, place the four Deep Past files in `deep_past/` and `oad.txt` in `cdli/`. The [manifest](methods/corpus/identity/sources.json) lists names, pinned copies and checksums. The folder passed to `--corpus` corresponds to the manifest's `public/` prefix. Entries under `official/` come from the Harvard deposit. The two optional flags are independent.

```sh
python -B reproduce.py all --archive "$archive" --workers 5 \
  --later /path/to/data.py --corpus /path/to/input-folder --output complete.json
```

## Interpret the output

Compare the emitted JSON with [aggregate.json](aggregate.json). Optional inputs add the later network, its counting variant and the document network. Without them, expect those entries to be absent. The numerical reference uses six decimal places. Optimizer paths and ties can vary with the compiler and numerical libraries. Examine fold warnings and changes in counts or coverage before interpreting small changes in distance.

- [Historical fits](methods/baseline/) produce the archived 61.61 and 136.28 km medians. The [visible-neighbor comparison](methods/analysis/neighbors.py) uses traffic in either direction as weights.
- [Conditional recovery](methods/terrain/run.py) uses only observed anchor pairs. A is straight-line, B is directed travel, and C duplicates B because no independent new journey met the date and evidence requirements. In the `case_file` section, E_sal and E_ul test the two branches of one dispatch and E_both tests their intersection. The west weights are sums over a broad band.
- [Joint grid recovery](methods/joint/run.py) places the concealed anchor and the ten unlocated towns together. Check the change for each town before taking the median. Each nominal region holds the other estimates fixed. The 0/15 coverage result makes those contours unsuitable for identifying a site.
- [The travel calculation](methods/terrain/forecast.py) compares matched legs across three cost recipes. The [published ranges](results/travel-ratios.csv) let you try new durations without rebuilding the graph. The [case file](CASE-FILE.md) explains when an exclusion would be justified.

The public package reproduces numerical analyses and aggregate scoring. It does not rerun the original external language models or supply their inputs, responses, or an expert collation of the tablets.

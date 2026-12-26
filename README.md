# poker_eval_faster

High-performance poker hand evaluation for Texas Hold’em using Cython-backed extensions. This package provides both a Python API and a convenient CLI to compute equities, hand rankings, and equity distributions efficiently.

> **Archived.** This Cython package is no longer used by the author's other projects, which moved to a
> separate Rust implementation. It is kept for reference.

## Features
- Evaluate one hand vs the entire range of possible opponents
- Exact postflop win/tie/loss event counts against two uniform random rivals:
  `evaluate_one_hand_vs_two_random(hero, board, dead_cards=(), current_board=False)`. Supports
  flop/turn/river and additional dead cards; ties are events, not pot shares.
  Counts compatible rival pairs per completed board without enumerating every
  pair. Uses the existing HandRanks table, no additional table or cache.
- Evaluate multiple hands against each other on a given board
- Estimate preflop or postflop split-pot equity against 1–9 uniform random opponents
  with reproducible Cython Monte Carlo and a statistical error bound
- Look up shipped preflop equity tables: each of the 169 hand classes against 1–9 random
  opponents, and exact class vs class for 2 or 3 players
- Get exact heads-up win/tie/total counts for two specific combos
- Build exact preflop heads-up lookup tables from canonical combo ids
- Aggregate combo-level HU lookups into hand classes such as `AA`, `AKs`, `AKo`
- Compute exact hand ranking and translate to category (e.g., PAIR, FLUSH)
- Get equity distributions across possible turn/river cards
- Fast core implemented in Cython (`poker_eval_faster/eval_cython`)

## Installation

### Prerequisites
- Python 3.11+
- A working C/C++ toolchain to build native extensions when installing from source

### Install with pip (recommended)
```bash
python3 -m pip install --upgrade pip
python3 -m pip install .
```

### Install with uv
```bash
uv add /path/to/poker_eval_faster
```

If another repository declares this project as a dependency, `uv` can build it directly through `pyproject.toml`; consumers do not need to run `setup.py build_ext --inplace`.

If you install from source, the target machine still needs a working C/C++ toolchain. To avoid that requirement for consumers, publish prebuilt wheels from CI.

### Development install
```bash
uv sync --extra dev
```

This creates or updates `.venv`, installs the project in editable mode, installs test tooling and Cython, and registers the CLI entry point `poker-eval`.

If you prefer to create the environment explicitly first:
```bash
uv venv
uv sync --extra dev
```

The day-to-day development workflow can be driven with `uv`. `setuptools` is still kept as the build backend because this project compiles Cython extensions.

## Data files and origin
The hand ranking table in `poker_eval_faster/data/` comes from the classic [TwoPlusTwoHandEvaluator](https://github.com/tangentforks/TwoPlusTwoHandEvaluator). The repository ships `HandRanks.dat.gz`, which is decompressed in memory on import; an uncompressed `HandRanks.dat` beside it (ignored by git) takes precedence. The `preflop_*.npy` tables in the same folder are built from this library by `scripts/build_preflop_equity_tables.py`.

## Quickstart (Python API)

Cards are encoded with ranks `2-9,T,J,Q,K,A` and suits `c,d,h,s`. Examples use string cards; integer ids `1..52` (`2c`, `2d`, `2h`, `2s`, `3c`, ... `As`) are also supported.

### Evaluate one hand vs all
```python
from poker_eval_faster import evaluate_one_hand_vs_all

hand = ['Tc', 'Qc']
board = ['Ad', 'Jh', '3s']
eq = evaluate_one_hand_vs_all(hand, board)   # returns float in [0, 1]
print(round(eq * 100, 2), '%')
```
The board needs 3 to 5 cards; this is not validated, and an empty board gives a wrong value
(use `preflop_equity_vs_random`). With `eq=False` it returns `[wins, ties / 2, losses]`.

### Evaluate multiple hands on a board
```python
from poker_eval_faster import evaluate_hands

hands = [['9c', '8c'], ['Tc', 'Td']]
board = ['Qh', 'Jh', '8s']
eqs = evaluate_hands(hands, board)  # list of equities per hand
print([round(v * 100, 2) for v in eqs])
```
A board under five cards is always completed with every runout: `incomplete_board` has no effect here.
With `eq=False` it returns all the wins, then all the ties; a k-way tie adds `1/k` to each tied hand.

### Hand ranking and category
```python
from poker_eval_faster import evaluate_rank, ranking_to_category

hand = ['Kh', 'Ah']
board = ['Th', 'Jh', 'Qh']
rank = evaluate_rank(board, hand)
category_id, category_name = ranking_to_category(rank)
print(rank, category_id, category_name)  # e.g., 36874 9 STRAIGHT_FLUSH
```

### Best five cards

`evaluate_best_hand(board, hand=())` returns a frozen `BestHand` with `rank`,
`board_indices`, and `hand_indices` (tuples relative to the supplied sequences).
Its `category` uses the existing `ranking_to_category` token; `description`
provides an English label including all kickers, e.g. `Two pair, Nines and
Sevens, Queen kicker`. These fields default to empty strings when constructing
`BestHand` with the original three arguments.
It accepts 5–7 distinct cards using the same string or integer encodings as
`evaluate_rank`. The selected five include kickers. Equivalent selections prefer
more board cards, then the lexicographically smallest pair of index tuples.
This is Hold’em selection; it does not impose Omaha hole-card constraints.

```python
from poker_eval_faster import evaluate_best_hand

best = evaluate_best_hand(['7d', 'Qs', '9h', '5h', '9c'], ['Tc', '7s'])
assert best.board_indices == (0, 1, 2, 4)
assert best.hand_indices == (1,)
```

### Monte Carlo equity against random opponents

```python
from poker_eval_faster import estimate_equity_vs_random

result = estimate_equity_vs_random(
    ["Ac", "Tc"], ["9c", "2d", "As"], num_opponents=7,
    samples=100_000, seed=42,
)
print(result.equity, result.error_bound_95)
```

Supports preflop (empty board), flop, turn and river, 2–10 players total, string or integer card IDs,
and optional `dead_cards=()`. Each sample completes the board and deals uniform
random rival hands without repeated cards. Hero receives `1/k` of the pot when
tied for first among `k` players. This assumes equal pot eligibility; it does
not model side pots or opponent ranges.
Set `current_board=True` to compare hands on the visible flop or turn without
dealing later community cards; it requires a flop, turn or river. The same option is available for exact
`evaluate_one_hand_vs_two_random`; exact heads-up comparison uses
`evaluate_one_hand_vs_all(..., incomplete_board=True)`.

The frozen `RandomEquityEstimate` returns `equity` in `[0, 1]`, sampled
`wins`, `ties`, `losses`, `samples`, the actual `seed`, and `mode="monte_carlo"`.
The event counts sum to `samples`; ties count shared first-place events, not
fractional wins. Pass the returned seed with the same inputs to reproduce a
call. Omitted seeds are generated automatically. Seeds are unsigned 64-bit
integers; samples must be integers in `1..2**63-1` and default to 100,000.

`error_bound_95` is the conservative two-sided Hoeffding radius
`min(1, sqrt(log(40)/(2*samples)))`, in probability units: approximately
**±0.43 percentage points at 100,000 samples**. Under independent uniform
sampling the interval, clipped to `[0, 1]`, covers the true equity with at least
95% probability; this is not a guaranteed error for each seed. A local PCG32
generator keeps concurrent calls independent of shared random state. Calls
always finish the requested sample count, without a time cutoff. Existing
exact APIs retain their behavior. For preflop without dead cards, the
precomputed tables below avoid sampling.

An [independent PokerStove validation](docs/random_equity_validation.md) compares
4,800 estimates with exact and 10M-sample references, including eight players
and preflop.

### Preflop equity tables
```python
from poker_eval_faster import preflop_class_equities, preflop_equity_vs_random

preflop_equity_vs_random("AKs", num_opponents=2)    # also accepts ["Ah", "Kh"]
preflop_class_equities(("AA", "KK"))                # ≈ (0.8195, 0.1805)
preflop_class_equities(("AKo", "QQ", "JTs"))        # in the given order
```

`preflop_equity_vs_random` returns the pot share of a hand against 1–9 uniform random
opponents, with ties split equally. Values for 1 and 2 opponents are exact; 3–9 come from
seeded 20M-sample Monte Carlo per class (95% Hoeffding radius ~0.03 pp). The value depends
only on the hand class, so any two cards resolve to their class.
`preflop_class_equities` returns exact class vs class equities for 2 or 3 classes, averaged
over every legal deal of their combos; three-way values are float32, and an impossible deal
such as `("AA", "AA", "AKs")` raises `ValueError`. Lookups take microseconds; the 3-way table
(~10 MB) is memory-mapped on first use.

Rebuild or check the tables with `scripts/build_preflop_equity_tables.py` (see Development Notes).

### Exact heads-up counts
```python
from poker_eval_faster import evaluate_heads_up_counts

counts = evaluate_heads_up_counts(['As', 'Ah'], ['Ks', 'Kh'])
print(counts.wins, counts.ties, counts.total)
print(round(counts.equity * 100, 2), '%')
```

### Exact river category histograms
```python
from poker_eval_faster import river_category_histograms

result = river_category_histograms(['Ac', 'Tc'], ['9c', '2d', 'As'])
print(result['hero'], result['opponent'])
hero_pct = {category: 100 * count / result['hero_total']
            for category, count in result['hero'].items()}
opponent_pct = {category: 100 * count / result['opponent_total']
                for category, count in result['opponent'].items()}
```

Returns `mode="exact"`, `opponent_scope="one_random_opponent"`, two category
count dictionaries and `hero_total` / `opponent_total`. Each dictionary includes
all nine names from `ranking_to_category`, including zero counts. This describes
final hand categories, not equity or win/tie/loss events.

Hero counts each unordered board completion once; opponent counts each legal
(completed board, two-card hand) pair, excluding hero and board cards. Normalize
each histogram by its own total. Without additional dead cards:

| Current board | Hero total | Opponent total |
| --- | ---: | ---: |
| Flop | 1,081 | 1,070,190 |
| Turn | 46 | 45,540 |
| River | 1 | 990 |

Optional `dead_cards=()` excludes additional known cards from both runouts and
opponent hands. Supports 3–5 board cards and string or integer card encodings.
The enumeration runs in Cython without the GIL using the existing HandRanks table.
Rebuild extensions after updating a development checkout.

### Build a heads-up lookup table
```python
from poker_eval_faster import (
    aggregate_heads_up_lookup_by_class,
    build_heads_up_lookup,
)

lookup = build_heads_up_lookup(combo_indices=[1298, 1311, 1325])  # KcKd, KhKs, AhAs; omit it for all 1326
class_counts = aggregate_heads_up_lookup_by_class(lookup)
print(class_counts[('AA', 'KK')].equity)
```

### Persist a preflop HU artifact
```python
from poker_eval_faster import read_hu_preflop_lookup, write_hu_preflop_lookup

write_hu_preflop_lookup("artifacts/hu_preflop.bin")  # full 1326-combo artifact
artifact = read_hu_preflop_lookup("artifacts/hu_preflop.bin")
print(artifact.lookup_combo_ids_ordered(1325, 1311))
```

Pass `combo_indices=[...]` only when you want a smaller subset for tests or smoke builds.
See [docs/hu_lookup.md](docs/hu_lookup.md) for the binary layout, combo metadata, and pair indexing rules.

### Persist a preflop 3-way class artifact
```python
from poker_eval_faster import read_three_way_class_lookup, write_three_way_class_lookup

write_three_way_class_lookup("artifacts/three_way_preflop.bin")  # full 169-class artifact
artifact = read_three_way_class_lookup("artifacts/three_way_preflop.bin")
print(artifact.lookup_labels_ordered("AA", "KK", "QQ").equities)
```

Pass `class_indices=[...]` only when you want a smaller subset for tests or smoke builds.
See [docs/three_way_class_lookup.md](docs/three_way_class_lookup.md) for the binary layout, class metadata, and multiset indexing rules.

### Exact three-way orders
```python
from poker_eval_faster import evaluate_three_way_orders, evaluate_three_way_ranges

counts = evaluate_three_way_orders([['As', 'Ks'], ['Qh', 'Jh'], ['9c', '9d']], ['2c', '7d', 'Th'])
print(counts.equities, counts.as_dict())
print(evaluate_three_way_ranges("AKs", "QQ-JJ", "T9s+").equities)  # preflop only
```
`order_counts` holds the 13 weak orders of `THREE_WAY_ORDER_LABELS`.

### Distributions (turn/river, experimental)
```python
from poker_eval_faster.experimental import distribution_one_hand_vs_all

dists = distribution_one_hand_vs_all(['2s', '6s'], ['Qs', 'Ks', '7c'], sort_distributions=True)
# flop: one row per turn card (rows sorted by mean equity), each with its sorted river equities
# turn: a single sorted array with the equity on each river card
```

### Utilities
The package also exposes helpers for conversions:
- `cards_to_int_array(cards: list[str]) -> np.ndarray`
- `int_to_cards(cards: list[int]) -> list[str]`
- `card_to_int(card: str) -> int`
- `canonical_combos() -> np.ndarray` returns the 1326 canonical combo ids used by the lookup builder
- `combo_id_to_str(combo_id) -> str` returns strings such as `AhAs`
- `combo_to_hand_class(combo) -> str` returns labels such as `AA`, `AKs`, `AKo`
- `HAND_CLASSES_169` exposes the stable 169-class ordering used by the 3-way artifact

## Command Line Interface (CLI)
After installation, the `poker-eval` command is available.

- Evaluate multiple hands on a board:
```bash
poker-eval "AcKc" "QdQh" --board 2hJh8s
```

- Evaluate one hand vs all hands (no `--evaluate` flag):
```bash
poker-eval "TcQc" --board AdJh3s
```

- Evaluate only the hand’s rank/category on a board:
```bash
poker-eval -e "KhAh" --board ThJhQh
```

- Compare on the current board, without completing it to five cards (one hand vs all only; ignored with several hands):
```bash
poker-eval "TcQc" --board AdJh3s -i
```

## Benchmarks
Basic, reproducible benchmarks are included.

- Monte Carlo latency across four scenarios, preflop and all postflop streets, 2/3/6/8/10
  players and 10k/100k/1M samples:
```bash
python benchmarks/benchmark_random_equity.py --repeats 7
python benchmarks/benchmark_random_equity.py --players 8 --samples 100000 --repeats 31
```
  JSON output separates package import (including HandRanks loading), the
  first call for each scenario, warm median and p95 latency. Timings include
  Python validation and result construction. The second command checks the
  eight-player target of warm p95 ≤100 ms per scenario/street.

  On a Ryzen 5 5600X, Python 3.13.15, Linux, 100,000 samples against seven
  randoms measured the following across those four scenarios (31 warm calls,
  September 2026). Package import including table loading took about 397 ms;
  this one-time cost is excluded from query latency.

  | Street | Warm median range | Worst scenario p95 |
  | --- | ---: | ---: |
  | Preflop | 23.0–29.0 ms | 36.0 ms |
  | Flop | 4.64–5.33 ms | 5.90 ms |
  | Turn | 3.53–4.49 ms | 4.64 ms |
  | River | 3.02–4.14 ms | 4.32 ms |

- Run the simple script (no extra deps):
```bash
python benchmarks/benchmark_basic.py --iters 50000
```
This prints ops/s and microseconds/op for:
- `evaluate_hands` (2 hands on flop)
- `evaluate_one_hand_vs_all` (flop)
- `evaluate_three_way_orders` (3 hands on flop)
- `evaluate_rank` (5 cards)

- Run the exact 3-range preflop benchmark script:
```bash
python benchmarks/benchmark_three_way_ranges.py --warm-iters 50 --baseline-iters 20
```
This reports:
- combos per range
- legal preflop triples
- canonical preflop matchups after suit-isomorphism grouping
- cold/warm timings for `evaluate_three_way_ranges`

- Run a subset benchmark for the 3-way class artifact builder:
```bash
python benchmarks/benchmark_three_way_class_lookup.py --classes AA,KK,QQ,AKs,AKo,KQs,KQo --chunk-size 64
```

- Run with pytest-benchmark (included in the `dev` extra):
```bash
pytest benchmarks -q --benchmark-min-time=0.1 --benchmark-columns=mean,stddev,median,ops
```

### Comparison with eval7/pyeval7 (optional)
A simple 7-card ranking throughput comparison is provided:
```bash
python benchmarks/benchmark_compare_eval7.py --iters 50000 --samples 2000
```
If you want to include external packages:
```bash
python -m pip install eval7
```
The script will use any that are available and print ops/s for side-by-side comparison.

## Testing
```bash
uv run python -m pytest tests -q
```

## Releases
GitHub Actions builds wheels and an `sdist` automatically for release tags that start with `v`.

Update `project.version` in `pyproject.toml` and refresh `uv.lock` with `uv lock`.
Commit and push those changes, then publish the matching tag:
```bash
git tag vX.Y.Z
git push origin vX.Y.Z
```

That triggers `.github/workflows/release.yml`, which:
- builds wheels for Linux, macOS, and Windows
- builds an `sdist`
- creates a GitHub Release for the tag
- uploads the generated artifacts to that release

To install from a tagged Git revision:
```bash
uv add "git+https://github.com/mamdf/poker_eval_faster.git@vX.Y.Z"
```

To install from a GitHub Release artifact, download the matching wheel for your OS/Python version and install it with `pip install <wheel-file>`.

## Development Notes
- Exact `3-way` preflop range evaluation uses in-memory canonical grouping over ordered combo triples; it is intended for bounded ranges rather than full-deck exhaustive artifacts.
- `scripts/build_hu_preflop_lookup.py` builds a disk artifact for preflop HU combo-vs-combo win/tie counts.
- `scripts/build_preflop_equity_tables.py` rebuilds the shipped `preflop_*.npy` tables and checks them against the
  library. HU takes ~2 min and random ~10 min. The exact 3-way step takes many hours (offsuit triples dominate) and
  resumes from `build/preflop_tables`; `--legacy-3way FILE` instead converts a verified legacy class table in seconds:
```bash
uv run python scripts/build_preflop_equity_tables.py build --processes 12 [--legacy-3way FILE]
uv run python scripts/build_preflop_equity_tables.py check --sample 200 [--old-hu FILE --old-3way FILE]
```
- `scripts/generate_pokerstove_three_way_fixture.py` and `scripts/generate_pokerstove_heads_up_fixture.py` refresh
  their snapshot fixtures from a local `ps-eval` binary (`POKERSTOVE_BIN` or `--ps-eval`).
- The generated `.c` files are committed on purpose: `pip install`, `uv sync` and the release wheels build
  in an isolated environment without Cython and compile them as they are. After editing a `.pyx` or `.pxd`,
  regenerate them and commit both; otherwise those installs keep the old code:
```bash
uv run python setup.py build_ext --inplace
```

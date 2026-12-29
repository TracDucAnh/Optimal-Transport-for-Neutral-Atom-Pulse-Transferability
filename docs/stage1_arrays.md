# Stage 1. Arrays

## Why

A distance that works on squares and fails on random arrays is of little use, and we would never notice if we only tested squares. The test set must cover the shapes real machines use, plus shapes chosen to be difficult. And it must do so evenly: if most arrays were alike, the common case would drown the rare one.

## What

400 arrays of 6 to 14 atoms, from 17 families in five classes.

| Class | Arrays | Families | What it tests |
|---|---|---|---|
| Lines | 80 | chain, ring, ladder, triangular ladder | ends against no ends, one row against two |
| Regular lattices | 100 | square, triangular, honeycomb, kagome, Lieb | two to six neighbours |
| Irregular | 100 | random filling, displaced lattice, random | many surroundings in one array |
| Clustered | 70 | pairs, triangles, mixed groups | strong inside, weak between |
| Sparse | 50 | lattice, random | weak coupling only |

![Samples of every family](../figures/families.png)

Each patch is one array. Lines join atoms within the blockade radius.

## How

1. **Draw** 120 candidates per family, 2040 in all, with sizes in equal shares.
2. **Check** each one: at least 5 µm between atoms, at most 38 µm from the centre (Pulser's `AnalogDevice` has the last word), and no gap above 1.2 Rb in the first three classes.
3. **Keep** 400. For each family we fill a grid of size, mean degree and spread of degree, always taking the emptiest cell. Even coverage is the point; a random pick would pile up in the middle.
4. **Split** into calibration and test, each with 100 *sources* (6–10 atoms, where pulses come from) and 100 *targets* (8–14 atoms, where they are sent).
5. **Prevent leaks.** No array may have a near twin (D0 < 0.1) in the other split, and a displaced lattice stays with its parent. Otherwise the test split would partly repeat calibration.

## Reproduce

```bash
.venv/bin/python scripts/generate_arrays.py     # data/candidates.jsonl, data/arrays.jsonl
.venv/bin/python scripts/plot_families.py       # the figure above, also for the paper
.venv/bin/python scripts/analyse_arrays.py      # every number the proposal quotes about the set
.venv/bin/python -m pytest tests/test_arrays.py
```

One line of `arrays.jsonl` is one array: positions (in Rb and in µm), bonds, parameters, seed, parent, split, role and descriptors. The same seed gives the same file, byte for byte.

## Watch out

- Triangles exist only with 6 and 12 atoms (multiples of 3).
- "Bond" uses a cutoff of 1 Rb; "connected" uses 1.2 Rb. A connected irregular array may therefore show few bonds.
- Changing a generator, or the order of the families, changes the data set and invalidates Stages 2 to 5.

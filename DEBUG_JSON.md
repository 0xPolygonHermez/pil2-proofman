# Debugging constraints and buses (`-d`)

`verify-constraints` (and `prove -d`) checks every AIR constraint, every global constraint and, with
`-d`, every bus (lookups, permutations, connections: whatever goes through the std `gsum`/`gprod`).

- `-d` with no file: everything, bus included.
- `-d debug.json`: the same, narrowed by the file. Every section is optional and only changes
  what it names; `{}` is the same as `-d`. `"bus": {"enabled": false}` turns the bus check off.

## How the bus check works

Each bus value is added to its opid with `+multiplicity` when proven and `-multiplicity` when
assumed. A bus is correct when every value cancels out.

`-d` keeps, per opid, a fixed-size sketch (an Invertible Bloom Lookup Table): every value is
summed into 3 of its cells, so the values that match cancel and only the unmatched ones remain,
and they can be read back exactly. Its memory does not depend on the size of the run. For every
opid that does not balance it prints the unmatched values and by how much each one is off:

```
✗ The following opids do not match [1]
  ► opid 1 (sum bus): 6 unmatched values
    ⁃ 3 assumed but not proven:
      [1000001,8080385116613232919]  x1  (hash 0x4a93a1de3236b1a8)
      ...
    ⁃ 3 proven but not assumed:
      ...
Running the detail pass, to see where the unmatched values come from (or -d tmp/debug_trace.json)
```

The sketch recovers up to about `2.4 × bus.capacity` unmatched values per opid. Past that it falls
back to sampled levels: level k keeps only the values whose hash puts them in a 1/2^(k+3) share, in a
smaller sketch, and the first level that decodes gives a random sample of exact unmatched values
plus an estimate of their total:

```
  ► opid 1: ~2272 unmatched values (estimated; a random sample of 71 below)
```

To get them all, raise `bus.capacity` or narrow down with `bus.opids`.

### Detail pass

Where a value was assumed or proven (air, instance, hint, rows) cannot be kept without storing
every value of the run, and which values do not match is only known once the whole bus is summed.
So a run with unmatched values runs a second, detail pass in the same process: it recomputes the
witness and tracks only those values, with their rows and their assume and prove counts. It
checks the same instances but only the bus: the constraints were checked by the first pass.

The detail pass is also written to `output.trace_path` (`tmp/debug_trace.json`), a config whose
`bus.trace_hashes` lists the unmatched values, to rerun it by hand with `-d`. With
`"bus": {"auto_detail": false}` the run stops after the sketch and only writes that file.

With `--gpu` both passes run on the device and give the same results as on the CPU.

## Format

```json
{
  "instances": {
    "mode": "all",
    "skip_tables": false,
    "list": [
      {
        "airgroup": "FiboCPU",
        "airs": [
          { "air": "FibonacciSquare", "instances": [{ "instance_id": 0, "constraints": [0, 2, 4] }] },
          { "air_id": 1 }
        ]
      }
    ]
  },
  "constraints": { "enabled": true, "max_print": 10 },
  "global_constraints": { "enabled": true, "ids": [0, 3] },
  "bus": { "enabled": true, "opids": [1, 7], "max_print": 10, "capacity": 4096, "auto_detail": true },
  "output": {
    "to_file": false, "file_path": "tmp/debug.log",
    "report_path": "tmp/debug_report.json", "trace_path": "tmp/debug_trace.json"
  }
}
```

Unknown keys are an error, so a typo or an old-format file does not silently do nothing.

### `instances`

- `mode`: `"all"` (default) checks every instance; `"only_listed"` checks only those in `list`.
- `skip_tables`: with `only_listed`, also leave out table instances not in `list`. Off by default:
  without its tables, every bus that uses them looks broken.
- `list`: airgroups, by `airgroup` (name) or `airgroup_id`, each with `airs`, by `air` (name) or
  `air_id`, each with `instances`. An airgroup without `airs`, or an air without `instances`,
  selects all of them. `constraints` restricts an instance to those constraint ids.

### `constraints`

- `enabled` (default `true`): `false` skips the AIR constraints, leaving the global constraints
  and the bus. Constraint checking is most of a verify run, so this is the fast way to iterate
  on a bus.
- `max_print` (default 10): rows printed per failing constraint.

### `global_constraints`

- `enabled`: default `true`, except with `only_listed` instances, where they cannot hold.
- `ids`: only these global constraints. Empty means all.

### `bus`

- `enabled` (default `true`): `false` skips the bus check.
- `opids`: only these buses. Empty means all.
- `max_print` (default 10): values printed per group.
- `capacity` (default 4096): cells per sketch partition, see above. The 12 sampled levels add
  `capacity / 8` cells per partition each, so an opid has `7.5 × capacity` cells. Host memory is
  about `7.5 × capacity × (7 + tuple length) × 8` bytes per opid (4.4 MB at the default with
  11-element tuples). With `--gpu` the device holds `7.5 × capacity × (3 + tuple length) × 24`
  bytes per opid, allocated up front for every tracked opid.
- `auto_detail` (default `true`): after a run with unmatched values, run the detail pass too.
- `trace_hashes`: run the detail pass over these values (hex or decimal) instead of the sketch.
  Normally taken from the generated `debug_trace.json`.
- `trace_values`: the same, naming the values themselves: each one a tuple of strings, decimal or
  `0x` hex, an extension element written `"[a, b, c]"`. For example
  `"trace_values": [["1302180"], ["0", "1", "[5, 0, 7]"]]`.

### `output`

- `to_file` (default `false`): write the unmatched values (both passes) to `file_path` instead
  of the log; the log keeps the per-opid summary. The file is emptied when the run starts.
- `file_path` (default `tmp/debug.log`).
- `report_path`: also write the findings as JSON (below).
- `trace_path` (default `tmp/debug_trace.json`): where a run with unmatched values writes the
  config of its detail pass.

With the automatic detail pass, `report_path` gets the detail report (rows included), with
`complete` and `estimated_total` from the sketch.

## Report

`ProofMan::get_debug_report()` returns what the last run found, and `output.report_path` writes it
as JSON. Field elements and hashes are strings, since JSON numbers lose precision past 2^53.

```json
{
  "buses": [
    {
      "opid": 1,
      "is_prod": false,
      "complete": true,
      "estimated_total": null,
      "values": [
        {
          "vals": ["1000001", "8080385116613232919"],
          "hash": "0x4a93a1de3236b1a8",
          "net": -1,
          "num_assumes": 1,
          "num_proves": 0,
          "origins": [
            {
              "airgroup_id": 0, "airgroup_name": "Lookup",
              "air_id": 0, "air_name": "Lookup0", "instance_id": 0,
              "hint_id": 0, "piop_name": "Lookup", "expression_names": ["f[0]", "f[1]"],
              "is_prod": false, "rows": [10]
            }
          ]
        }
      ]
    }
  ]
}
```

- `buses` lists only the opids that do not balance; empty means every bus matched.
- `is_prod`: product bus or sum bus; the two may reuse an opid, so `(opid, is_prod)` names a bus.
- `complete`: false when the sketch could not recover every unmatched value; `values` is then a
  random sample.
- `estimated_total`: when not complete, the estimated number of unmatched values (`null` when
  even the sampled levels could not decode).
- `vals`: the tuple, extension elements flattened.
- `net`: proves minus assumes.
- `num_assumes`, `num_proves`, `origins`: detail pass only (`null` and `[]` after a sketch run).
  `air_id`, `air_name` and `instance_id` are `null` for a global (airgroup-level) bus term.

## From the previous format

| before | now |
|---|---|
| `instances: [...]`, `air_ids`, `instance_ids` | `instances.list`, `airs`, `instances` |
| `skip_prover_instances: true` | `instances.mode: "only_listed"` (tables are now kept) |
| `global_constraints: [...]` | `global_constraints.ids` |
| `n_print_constraints` | `constraints.max_print` |
| `std_mode` | `bus` (now on by default with `-d`) |
| `std_mode.n_vals` | `bus.max_print` |
| `std_mode.fast_mode` | gone: the sketch reports the values in one pass |
| `std_mode.debug_values` | `bus.trace_values` (or `bus.trace_hashes`) |
| `std_mode.print_to_file` | `output.to_file` |
| `store_row_info` | gone: the detail pass always stores rows |
| per-instance `hint_ids`, `rows` | gone |

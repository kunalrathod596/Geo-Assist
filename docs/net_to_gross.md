# Net-to-gross from a facies volume

Input: a most-likely-facies SEG-Y volume coded 1 = clean sand, 2 = shaly sand,
3 = shale, 0 = no data. Output: N/G and net-sand maps in two-way time.

```bash
geoassist ng scan facies.sgy                                   # look first
geoassist ng run  facies.sgy -o ng_out --tmin 582 --tmax 1670  # then compute
geoassist ng run  --help                                       # every option
```

The SEG-Y file is opened read-only and streamed in blocks. A fixed-length trace
flag of 0 is accepted, so no `_corr.sgy` copy is needed.

## The choice you have to make: mixed voxels

A smoothed facies volume holds fractional codes such as 1.4. They are averages
of neighbouring voxels, not facies. An average of clean sand (1) and shale (3)
is 2, which reads as shaly sand although none is there. The same average can
land exactly on 2.0, and then it cannot be told apart from real shaly sand.

| `--mixed` | Net | Gross |
|---|---|---|
| `notebook` (default) | clean sand: exact codes only. Shaly sand: includes mixed voxels that round to 2 | all voxels |
| `exclude` | exact codes only | all voxels |
| `round` | nearest code | all voxels |
| `drop` | exact codes only | exact codes only |

`notebook` repeats the original calculation, so old and new results can be
compared. It biases clean sand low, because mixed voxels are in gross but never
in clean net. `NG_SUMMARY.md` always lists all four. With an unsmoothed volume
all four agree, so use one if you have it.

## Other definitions

- **Gross** (`--gross`): `envelope` is first to last live sample, including any
  zeros between them. `live` counts live samples only.
- **Interval**: `--tmin` and `--tmax` are constant times and both are included.
  Gross is therefore the live part of a time slab, not a reservoir zone between
  horizons.
- **Net** is in ms TWT. It is not a thickness in metres.
- **Codes**: `--clean 1 --sand 1,2 --classes 3`.
- **Header bytes**: 189, 193, 181, 185 and scalar 71, changed with `--iline-byte` etc.

## Outputs

| File | Content |
|---|---|
| `NG_SUMMARY.md` | warnings, settings, comparison of the four treatments |
| `ng_maps.png` | four maps |
| `NG_clean_sand.xyz`, `NG_sand.xyz` | ratio |
| `Net_clean_sand_ms.xyz`, `Net_sand_ms.xyz`, `Gross_ms.xyz` | ms TWT |
| `ng_traces.csv` | everything, with inline and crossline |
| `run_parameters.json` | settings used |

Names differ from the notebook: its `Net_sand.xyz` held the N/G ratio for all
sand (now `NG_sand.xyz`), and its `sand.xyz` held net clean sand in ms (now
`Net_clean_sand_ms.xyz`).

## Bundle for RHEL 8.6

`./packaging/rhel8/build.sh` needs only Docker. It runs the tests, builds a
folder with Python and all libraries inside, checks that nothing needs a glibc
newer than 2.28, and runs the result in a clean `rockylinux:8.6` container
without network. The file is `dist/geoassist-<version>-rhel8.tar.gz`.

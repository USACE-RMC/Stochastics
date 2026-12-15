# Reproducing published scans

A scan is deterministic: rerunning it over the same cached archive objects with the same library versions
reproduces every byte of its checkpoints, candidate tables, and scan products. Their last bits depend on the
FFT implementation, though. Where two placements of a watershed kernel tie exactly, or where consecutive
windows share an exactly equal best value, as happens when a storm lies wholly inside several overlapping
windows, rounding in the FFT decides which placement or window is reported, and SciPy releases round
differently. A published record therefore reproduces bit for bit only in the numerical environment that
produced it. A newer environment gives the same values to the printed precision, but it can report a
different one of the tied placements or windows.

## A reference environment

The published Duwamish scan products were computed with Python 3.12, NumPy 2.4.6, and SciPy 1.15.2, by
an earlier implementation of this data plane. A reference environment runs stochastics from its
source tree, without installing it, and needs only the packages that the scan and product commands import:

```powershell
py -3.12 -m venv reference-scipy-1.15.2
reference-scipy-1.15.2\Scripts\python.exe -m pip install numpy==2.4.6 scipy==1.15.2 zstandard==0.25.0 pyarrow==25.0.1 psutil==7.2.2
$env:PYTHONPATH = "<Stochastics checkout>\src"
reference-scipy-1.15.2\Scripts\python.exe -m stochastics.gridded scan --geometry duwamish.geometry --first-start 1979-02-01T00 --last-start 2024-12-31T23 --duration 72 --work-root work-reference --report scan-reference.json
```

The [scanning guide](../guides/forcing-scans.md) shows the geometry, fetch, and products commands. Give each
environment its own work root: year checkpoints record the library versions that computed them, and a scan
refuses to reuse a checkpoint written under other NumPy or SciPy versions.

## The Duwamish reproduction

The scan geometry was built from the published domain and watershed files, and the archive objects were
fetched once into the chunk cache. The same scan and products commands then ran in the reference environment
and in the development environment, and each products run compared its files with the published ones.

### Scan geometry

| Quantity | Value |
|---|---|
| Grid | 748 by 465 cells at latitude index 2751 and longitude index 706 |
| stormhub-binary kernel | 56 by 128 cells at (503, 211); 2397 cells; 92,121 valid placements, 5,808 on the stride-4 lattice |
| area-fraction kernel | 56 by 128 cells at (503, 211); weight sum 2154.1796090240823; 90,838 valid placements |

### Archive

| Quantity | Value |
|---|---|
| Stores | 1979 through 2025 (47 stores) |
| Chunk objects read by the scan | 58,842 |
| Objects fetched cold | 58,821 (11.49 GB), 0 absent at the source |
| Cold fetch wall time | 10.9 min |
| Cache size after the fetch | 11.61 GB |

### Scans

Each scan scored 402,504 hourly 72-hour windows, from 1979-02-01T00 through 2024-12-31T23, with both kernels. The current implementation reuses its transform, scoring, and decompression buffers and keeps `legacy-float32` window sums as exact float64 unit sums; the first implementation allocated those buffers for every batch.

| Environment | Implementation | Python | NumPy | SciPy | Year workers | Wall time | Peak memory | Largest FFT-versus-direct difference | Largest home identity difference |
|---|---|---|---|---|---|---|---|---|---|
| reference | first implementation | 3.12.10 | 2.4.6 | 1.15.2 | 12 | 40.7 min | 12.61 GB | 1.3e-14 | 1.8e-14 |
| reference | current implementation | 3.12.10 | 2.4.6 | 1.15.2 | 20 | 18.3 min | 17.22 GB | 1.3e-14 | 1.8e-14 |
| development | current implementation | 3.14.3 | 2.5.3 | 1.18.1 | 20 | 16.6 min | 17.47 GB | 1.2e-14 | 1.9e-14 |

In the reference environment the two implementations wrote identical bytes in all 94 candidate and checkpoint files.
The first reference scan shared the machine with test runs for part of its wall time.

### Scan products

| Product | Reference environment | Development environment |
|---|---|---|
| `observed_ams_duwamish.csv` | identical | 1 line differs |
| `transposed_max_duwamish.csv` | identical | 322 lines differ |
| `scan_crosscheck_duwamish.csv` | identical | 2 lines differ |

In the reference environment all three products are identical to the published files, byte for byte.
In the development environment all three products differ from the published files; the next section describes every difference.

### Differences in the development environment

The two environments' candidate tables hold the same 402,504 rows. Window starts, stamp counts, and valid-placement counts are identical, and means differ only in their last bits: by at most 1.9e-15 relative for best means and 9.7e-15 for home means. The stormhub-binary kernel's best placement differs in 7,123 rows. In 1,640 of them both environments report the same best mean, so they broke an exact tie between placements differently; in the other 5,483, round-off ordered placements with equal or nearly equal means differently.

The published 1993 annual maximum shows a tie between windows. Both environments report 3.488647 in, from the window starting 1993-01-23T18 in the reference environment and 1993-01-23T17 in the development environment: the two windows' home means are equal in the development environment and adjacent floating-point numbers in the reference environment, and the first maximum wins.

| Window start | Reference environment home mean, mm (bits) | Development environment home mean, mm (bits) |
|---|---|---|
| 1993-01-23T17 | 88.6116410683954 (`4056272520946985`) | 88.61164106839541 (`4056272520946986`) |
| 1993-01-23T18 | 88.61164106839541 (`4056272520946986`) | 88.61164106839541 (`4056272520946986`) |

| `transposed_max_duwamish.csv` rows | Count |
|---|---|
| Same window and values; rank number shifted | 153 |
| Window moved; equal values | 158 |
| Window moved; equal full-lattice value and placement, other stride-4 value | 7 |
| Found only in the published file | 4 |
| Found only in the development environment's file | 3 |

Of the 165 windows that moved, 88 moved by one or two hours, and the largest move was 27 hours. The development series holds 2,303 declustered peaks and the published series 2,304. Rows found in only one file are windows that declustering kept in one environment and not in the other; declustering keeps a window only when no kept window lies within 71 hours of it, so a moved window can change which of its neighbors are kept.

| `scan_crosscheck_duwamish.csv` check | Published | Development environment |
|---|---|---|
| `n_declustered_peaks` | 2304 | 2303 |
| `ranked1378_match_24h` | 0.910740 | 0.911466 |

### Reruns

Rerunning the development-environment scan reused all 46 year checkpoints and finished in 4 s, and rerunning the products command reproduced all three products byte for byte.

### Scan time

The scans ran against the warm cache on one laptop with an Intel Core Ultra 9 185H processor (16 cores, 22 logical processors) and 64 GB of memory. In the reference environment the current implementation took 18.3 min with 20 year workers, and the first implementation 40.7 min with 12. The development-environment scan took 16.6 min with 20 year workers. The FFT stage is limited by memory bandwidth rather than by cores, so more year workers add little throughput on this machine.

## Reproducing published storm catalogs

The same cached archive reproduces the published storm catalogs of the Duwamish and Kanawha builds. The `stats` command computed every row of each build's `storm-stats.csv`, identical to the published file byte for byte once put in the build's row order, and `rank` reproduced each build's `ranked-storms.csv` from those rows. The `catalog` command then rebuilt both 1,378-storm catalogs from the accepted statistics and ranking tables:

| Build | Content fingerprint | Blob size | Wall time | Peak memory |
|---|---|---|---|---|
| Duwamish | `b51fce263b8badc1464848654546eff523e92392a65df8f98db641e5df7d630f` | 8.91 GB | 156 s | 0.30 GB |
| Kanawha | `b73a9bfd50115d6bcfe70342ea37686496510e6723858524c3a611e7b8ae1e12` | 26.98 GB | 324 s | 0.34 GB |

Both fingerprints equal those of the catalogs that `stochastics.catalog.readers.read_stormhub_catalog` binds from the builds' DSS files, so every storm block, footprint, and source field matches. For the Duwamish domain, sampling maps built with GDAL 3.8.4, the release of the published builds, and with GDAL 3.12.4 sample identical cells.

### Native rebuilds and tied windows

The statistics table rounds each window's mean, so neighbouring windows can share a mean exactly, and a ranking must order those ties. stormhub ordered them by the row order of its statistics table, which is the order its worker processes finished in. A native rebuild orders them from the window starts alone: `stochastics gridded stats` writes its rows in ascending start order, `stochastics gridded rank` under its default profile orders equal means as pandas' quicksort orders them over that row order, and `--profile strict` puts the earliest start first whatever the row order. None of these gives the tie order that a stormhub build's workers produced.

A native rebuild of a stormhub-era catalog therefore has the same statistics as the build, but some tied storms are shifted by a day, so its blocks and its content fingerprint differ. A rebuild has a stormhub build's fingerprint only when it ranks the build's statistics rows in the build's row order, or uses the build's own `ranked-storms.csv`, as the reproduction above did.

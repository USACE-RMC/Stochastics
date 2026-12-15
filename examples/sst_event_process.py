"""Consume exported IID SST events as full Poisson years, without .NET.

Generate Poisson counts at manifest.arrival_rate before requesting the matching
number of IID events. Save those counts alongside the event product. A response
model can replace target_depth here with its independently computed event response.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from stochastics.sampling.events import read_product
from stochastics.sampling.annual import accumulate_years, estimate_exceedance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path)
    parser.add_argument("counts", type=Path)
    parser.add_argument("--thresholds", type=float, nargs="+", required=True)
    args = parser.parse_args()
    metadata, events = read_product(args.events)
    if metadata["contract"] not in ("stochastics.sst.events","stochastics.sst.parent-events") or metadata["weight_scope"] != "iid-event":
        raise ValueError("A full Poisson process requires IID event likelihoods.")
    counts = np.load(args.counts, allow_pickle=False)
    years = accumulate_years(counts, events["target_depth"], events["log_event_likelihood_ratio"])
    result = estimate_exceedance(years, args.thresholds)
    print(json.dumps({"arrival_rate":metadata["arrival_rate"], "years":len(counts),
        "results":{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in result.items()}},indent=2))


if __name__ == "__main__":
    main()

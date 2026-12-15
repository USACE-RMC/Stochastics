"""Render observed-fit and fixed-parent Monte Carlo recovery as separate panels."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import genpareto, genextreme
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    receipt=json.loads((args.run/"receipt.json").read_text(encoding="utf-8"))
    fit=receipt["fit"]
    with np.load(args.run/"observed-peaks.npz",allow_pickle=False) as data:
        peaks=np.sort(data["depths_mm"])
    p=(np.arange(len(peaks))+.5)/len(peaks)
    predicted=fit["threshold_mm"]+genpareto.ppf(p,fit["hydrologic_shape"],scale=fit["scale_mm"])
    fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout="constrained")
    axes[0].plot(predicted,peaks,"o",ms=3,color="#176b87",alpha=.65)
    extent=max(peaks.max(),predicted.max())*1.03
    axes[0].plot([0,extent],[0,extent],"--",color=".4",lw=1)
    axes[0].set(xlabel="Fitted GPD quantile + threshold (mm)",ylabel="Observed 24-hour basin peak (mm)",
                title="Observed-basin fit: 703 separated peaks",xlim=(15,extent),ylim=(15,extent))
    t=np.geomspace(1.1,1500,250)
    axes[1].plot(t,genextreme.isf(1/t,-fit["hydrologic_shape"],loc=fit["gev_location_mm"],scale=fit["gev_scale_mm"]),
                 color=".2",lw=1.6,label="Mapped GEV parent")
    depths=receipt["thresholds_mm"]
    axes[1].plot(1/np.array(receipt["poisson_aep"]),depths,"o",color="#d55e00",label="Poisson–GPD + SST + full weights")
    axes[1].plot(1/np.array(receipt["annual_aep"]),depths,"x",ms=8,color="#0072b2",label="Direct GEV + aligned SST")
    axes[1].set(xscale="log",xlabel="Annual return period (years)",ylabel="24-hour basin-average depth (mm)",
                title="200,000 years per path; fixed fitted parent")
    axes[1].legend(fontsize=8,loc="upper left")
    for ax in axes: ax.grid(alpha=.22)
    fig.suptitle("Duwamish SST parent recovery",fontsize=15)
    fig.savefig(args.output,dpi=180)


if __name__ == "__main__":main()

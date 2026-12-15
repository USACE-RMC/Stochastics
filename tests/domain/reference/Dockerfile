# The throwaway image that runs the SLAM-SIGSIM stage scripts for the reference outputs (README.md).
# The library pins are slam-plugin's requirements.txt at acb2edd, less the storage and SDK packages the
# stages never import (zarr, s3fs, fsspec, cc_py_sdk).
FROM python:3.12-slim
# rasterio's bundled GDAL links the system expat.
RUN apt-get update && apt-get install -y --no-install-recommends libexpat1 && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir \
      "numpy==1.26.*" "pandas==2.2.*" "scipy==1.15.*" "xarray==2024.11.*" "netCDF4==1.6.*" "numba==0.61.*" \
      "rasterio==1.4.*" "fiona==1.10.*" "shapely==2.0.*" pyproj affine pyshp "statsmodels==0.14.*" \
      "geopandas==1.1.3" "lmoments3==1.0.8" "dask[array]>=2024.11,<2025"
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
WORKDIR /run

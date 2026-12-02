# Training environment for this study.
#
# DERIVED FROM the CODE-AE Dockerfile. Upstream (and 10 of the 11 experiment
# folders) pinned `nvcr.io/nvidia/pytorch:20.08-py3`, but the image actually used
# to produce the published results -- available locally as `codeae` -- is
# built from 24.04. Only `d1/code/Dockerfile` had been updated to match. This
# file records the base that was really used.
#
# Verified contents of `codeae`:
#   Python 3.10.12   torch 2.3.0a0+6ddf5cf85e.nv24.04   CUDA 12.4.1
#   numpy 1.24.4     pandas 1.5.3   scikit-learn 1.2.0
#   scipy 1.12.0     matplotlib 3.8.4   xgboost 2.0.3
#   seaborn          NOT installed  <- plotting scripts must run on the host
#
# Build:
#   docker build -t codeae -f docker/Dockerfile .
# Run:
#   docker run --rm --gpus all --ipc=host \
#     -v /path/to/workspace:/workspace -w /workspace \
#     codeae python scripts/train_model.py --model original --drug tem --seed 1

FROM nvcr.io/nvidia/pytorch:24.04-py3

RUN apt-get update && apt-get install -y build-essential && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir \
      numpy==1.24.4 \
      pandas==1.5.3 \
      scikit-learn==1.2.0 \
      scipy==1.12.0 \
      matplotlib==3.8.4 \
      xgboost==2.0.3

# Uncomment to run the plotting scripts inside the container as well.
# The published figures were produced on the host, so this is left off to keep
# the image identical to the one that generated the results.
# RUN pip install seaborn

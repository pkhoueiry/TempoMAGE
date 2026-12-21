# TempoMAGE

<p align="center">
    <img src="docs/tempomage-workflow.svg" alt="TempoMAGE training and prediction workflow and model architecture" width="100%">
</p>

**TEMPOral data Prediction of histone Modifications in Accessible GEnome**

TempoMAGE predicts the presence or absence of H3K27ac in open chromatin regions
at an unmeasured time point. It combines DNA sequence, chromatin accessibility
(read depth and fold-change), gene expression, and H3K27ac information from a
reference time point. The output is a binary H3K27ac prediction for each region.

## Changes in this updated version

- Updated the runtime to Python 3.12 and TensorFlow 2.22, with matching `tf-keras` support for the legacy SavedModel.
- Added `requirements.txt` and documented isolated-environment installation.
- Updated model loading and evaluation for the newer Keras APIs.
- Replaced the per-sequence sklearn encoding loop with vectorized NumPy one-hot encoding, preserving base ordering and speeding up test-data preparation.
- Added output-directory validation/creation and clearer metric names in the test script.
- Kept the model architecture and pretrained weights unchanged. Reported results use the included pretrained model, not a retrained model.

## Dependencies

Install the compatible dependencies in an isolated Python 3.12 environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Dataset

The `dataset/` directory contains:

- `training_data.tar.xz`: example training data.
- `testing_data.tar.xz`: test data for the included model.
- `tempoMAGE_savedmodel.tar.xz`: pretrained model used for prediction/testing.

## Usage

Both scripts accept `--help` for the full list of command-line options.

### Test with the included model

Extract the test data and pretrained model, then run inference:

```bash
mkdir -p testing_data tempoMAGE_savedmodel out_test
tar -xJf dataset/testing_data.tar.xz -C .
tar -xJf dataset/tempoMAGE_savedmodel.tar.xz -C .
python test_tempoMAGE.py \
    --testing_data testing_data/ \
    --output_dir out_test/ \
    --model tempoMAGE_savedmodel/
```

The test run writes `test_prediction.bed` and ROC, PR, and confusion-matrix
plots into `out_test/`. With the included model and test set (27,002 regions),
the updated run produced accuracy 0.868, ROC AUC 0.937, and PR AUC 0.955.

### Train on the example training data

```bash
mkdir -p training_data output_dir
tar -xJf dataset/training_data.tar.xz -C .
python train_tempoMAGE.py \
    --training_data training_data/ \
    --output_dir output_dir/ \
    --epochs 50 \
    --save yes
```


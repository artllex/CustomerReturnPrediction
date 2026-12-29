# Customer Return Prediction

**[Read the original training script](train_model_return.py)**

This script covers household-level purchase history, cohort filters, preprocessing, feature selection, LightGBM training, calibration, evaluation by segment and drift analysis. The Optuna experiment uses a custom score contrasting average predictions for positive and negative outcomes. It is disabled in this snapshot.

## Source and reproducibility

The file above is an unchanged historical source snapshot, including exploratory branches and comments. It requires the original data environment and supporting modules that are not bundled here. It contains database access calls. Review the source before running it. No customer dataset, credentials or trained model files are included.

## Separate synthetic example

The [runnable example](examples/README.md) is a later, simplified reconstruction. Run its commands from the `examples` directory. Its tests and metrics apply only to generated data. They do not validate the historical model.

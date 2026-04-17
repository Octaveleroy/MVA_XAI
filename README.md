# From Attention to Activation: Unravelling the Enigmas of Large Language Models

Tiffney Aina, Lahna Bekri, Octave Leroy

# Architectures

* **data**: contains the dataset of nanogpt used to train our GPT-like models
* **tests**: contains experimentation to recreate the paper, `test_from_scratch.py`, and `metrics_post_training.py` to get other metrics and assess performance of the models.
* **visualizations/visu.py**: extracts data internal to the model to process the plots.
* **metrics.py**: metrics of the paper
* **model.py**: contains the model implementation

## Note on Project History

This project was built using **nanoGPT** as a codebase. During development, we realized that the inherited commit history was extensive and included a lot external contributions.

To ensure a clean presentation we decided to reset the repository to a single "Initial Commit." Although the current commit history may show one unique entrie, all team members contributed equally to the code implementation and the report redaction.

## Usage

The parameters we used to do experiments are default in the files.

### Standard comparison

To launch training, the optimizer benchmark and generate the base graphs:
```bash
python -m tests.test_from_scratch
```

To launch metrics to evaluate the test set:
```bash
python -m tests.metrics_post_training
```
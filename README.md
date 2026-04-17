# From Attention to Activation: Unravelling the Enigmas of Large Language Models

Tiffney Aina, Lahna Bekri, Octave Leroy

# Architectures

* **data**: contains the dataset of nanogpt used to train our GPT-like models
* **tests**: contains experimentation to recreate the paper, `test_from_scratch.py`, and `metrics_post_training.py` to get other metrics and assess performance of the models.
* **visualizations/visu.py**: extracts data internal to the model to process the plots.
* **metrics.py**: metrics of the paper
* **model.py**: contains the model implementation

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
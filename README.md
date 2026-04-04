# Transformer Topic Classification

This folder contains follwing files:

- `train.py`: a PyTorch-style tweet topic classifier using a built-in Transformer encoder.
- `attention_demo.py`: a small from-scratch scaled dot-product attention lesson for classroom explanation.
- `predict/inference.py`: a separate inference script for predicting new tweet topics after training.
- `config.yaml`: one central file to control dataset, model, training, paths, and inference defaults.
- `transformer_stages/`: numbered stage files so you can explain the Transformer pipeline step by step.

## Dataset

The training script uses the Hugging Face dataset `cardiffnlp/tweet_topic_single`, which contains six tweet-topic labels:

- `arts_&_culture`
- `business_&_entrepreneurs`
- `pop_culture`
- `daily_life`
- `sports_&_gaming`
- `science_&_technology`

Source:

- [cardiffnlp/tweet_topic_single](https://huggingface.co/datasets/cardiffnlp/tweet_topic_single)

Implementation note:

- the training script downloads the raw dataset split files into `data/tweet_topic_single/` inside the project root the first time you run it
- on later runs, it reuses the local files automatically

## Install

```bash
pip install torch datasets matplotlib pyyaml
```

## Run The Classifier

```bash
python train.py
```

The script now reads settings from `config.yaml`, including:

- dataset splits and local dataset directory
- max train, validation, and test samples
- model size and tokenizer settings
- training epochs, batch size, seed, and sample printing frequency
- checkpoint and confusion-matrix output paths

## Numbered Teaching Stages

The reusable Transformer code is now split into numbered stage files inside `transformer_stages/`:

- `stage_00_utils.py`: seed setup
- `stage_01_tokenization.py`: regex tokenization
- `stage_02_vocab.py`: vocabulary building and integer encoding
- `stage_03_dataset_and_batching.py`: dataset objects, padding, attention masks, and dataloaders
- `stage_04_positional_encoding.py`: sinusoidal positional encoding
- `stage_05_model.py`: embedding, encoder, pooling, and classification head
- `stage_06_training_and_metrics.py`: epoch loop, sample printing, confusion matrix, and per-class accuracy
- `stage_07_inference.py`: single-text batch creation and prediction

`topic_classifier_lib.py` remains as a thin wrapper, so the training and inference scripts still import cleanly while you teach from the numbered files.

What it does:

- loads tweet-topic data from Hugging Face
- stores the dataset files locally in the project root and reuses them on later runs
- builds a simple vocabulary from the training tweets
- tokenizes with a lightweight regex tokenizer
- uses `nn.Embedding` + positional encoding + `nn.TransformerEncoder`
- prints every 10th sample prediction during training, validation, and test
- prints the confusion matrix and per-class accuracy after test evaluation
- saves a confusion matrix heatmap as a JPEG file
- saves a checkpoint bundle for later inference

Example printed showcase lines:

- tweet text
- gold label
- predicted label
- confidence

Final evaluation also produces:

- a confusion matrix in the terminal
- per-class accuracy in the terminal
- a saved JPEG confusion matrix image for lecture slides or live demonstration

Training also saves:

- `artifacts/topic_classifier.pt` by default, which is used by the inference script

## Run Inference

After training, classify a single tweet:

```bash
python predict/inference.py --text "Pakistan won a thrilling cricket match today"
```

Or classify many lines from a file:

```bash
python predict/inference.py --input-file sample_inputs.txt
```

If you do not pass `--input-file`, inference will use the file set in `config.yaml`.

The inference script prints:

- input text
- predicted label
- prediction confidence
- probability for every class

## Run The Attention Demo

```bash
python attention_demo.py
```

This script prints:

- query, key, and value matrices
- raw dot-product scores
- scaled scores
- attention weights after softmax
- final weighted output


Developed with 🤍 Codex

import argparse
import os
import sys

import torch


CURRENT_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config_utils import load_config, resolve_config_path
from topic_classifier_lib import TransformerTopicClassifier, Vocab, predict_text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference for tweet topic classification")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--text", help="Single text to classify")
    parser.add_argument("--input-file", help="Optional text file with one input per line")
    return parser.parse_args()


def load_artifacts(checkpoint_path: str, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    vocab = Vocab(stoi=checkpoint["vocab_stoi"], itos=checkpoint["vocab_itos"])
    label_names = checkpoint["label_names"]
    model_config = checkpoint["model_config"]

    model = TransformerTopicClassifier(
        vocab_size=len(vocab),
        num_classes=len(label_names),
        pad_idx=vocab.pad_idx,
        d_model=model_config["d_model"],
        nhead=model_config["nhead"],
        num_layers=model_config["num_layers"],
        dim_feedforward=model_config["ffn_dim"],
        dropout=model_config["dropout"],
        max_len=model_config["max_length"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, vocab, label_names, model_config["max_length"]


def load_inputs(args: argparse.Namespace, config: dict) -> list[str]:
    texts = []
    if args.text:
        texts.append(args.text)
    input_file = args.input_file or config["inference"].get("input_file")
    if input_file:
        with open(resolve_config_path(config, input_file), "r", encoding="utf-8") as handle:
            texts.extend([line.strip() for line in handle if line.strip()])
    if not texts:
        raise SystemExit("Provide --text or --input-file for inference.")
    return texts


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint_path = resolve_config_path(config, config["paths"]["checkpoint_path"])
    model, vocab, label_names, max_length = load_artifacts(checkpoint_path, device)
    texts = load_inputs(args, config)

    print(f"Using checkpoint: {checkpoint_path}")
    print(f"Using device: {device}")

    for index, text in enumerate(texts, start=1):
        predicted_label, confidence, probabilities = predict_text(
            model=model,
            text=text,
            vocab=vocab,
            label_names=label_names,
            max_length=max_length,
            device=device,
        )
        print(f"\nInput #{index}")
        print(f"text       : {text}")
        print(f"prediction : {predicted_label}")
        print(f"confidence : {confidence:.4f}")
        print("class probs:")
        for label_name, probability in zip(label_names, probabilities):
            print(f"  {label_name:28s} {probability:.4f}")


if __name__ == "__main__":
    main()

import argparse
import os
import urllib.request

import torch
from datasets import load_dataset
from torch import nn

from config_utils import load_config, resolve_config_path
from topic_classifier_lib import (
    TransformerTopicClassifier,
    Vocab,
    build_confusion_matrix,
    build_dataloader,
    maybe_limit_split,
    print_per_class_accuracy,
    run_epoch,
    save_confusion_matrix_figure,
    set_seed,
)


RAW_SPLIT_URLS = {
    "test_2020": "https://huggingface.co/datasets/cardiffnlp/tweet_topic_single/raw/main/dataset/split_temporal/test_2020.single.json",
    "test_2021": "https://huggingface.co/datasets/cardiffnlp/tweet_topic_single/raw/main/dataset/split_temporal/test_2021.single.json",
    "train_2020": "https://huggingface.co/datasets/cardiffnlp/tweet_topic_single/raw/main/dataset/split_temporal/train_2020.single.json",
    "train_2021": "https://huggingface.co/datasets/cardiffnlp/tweet_topic_single/raw/main/dataset/split_temporal/train_2021.single.json",
    "validation_2020": "https://huggingface.co/datasets/cardiffnlp/tweet_topic_single/raw/main/dataset/split_temporal/validation_2020.single.json",
    "validation_2021": "https://huggingface.co/datasets/cardiffnlp/tweet_topic_single/raw/main/dataset/split_temporal/validation_2021.single.json",
    "train_random": "https://huggingface.co/datasets/cardiffnlp/tweet_topic_single/raw/main/dataset/split_random/train_random.single.json",
    "validation_random": "https://huggingface.co/datasets/cardiffnlp/tweet_topic_single/raw/main/dataset/split_random/validation_random.single.json",
    "test_coling2022_random": "https://huggingface.co/datasets/cardiffnlp/tweet_topic_single/raw/main/dataset/split_coling2022_random/test_random.single.json",
    "train_coling2022_random": "https://huggingface.co/datasets/cardiffnlp/tweet_topic_single/raw/main/dataset/split_coling2022_random/train_random.single.json",
    "test_coling2022": "https://huggingface.co/datasets/cardiffnlp/tweet_topic_single/raw/main/dataset/split_coling2022_temporal/test_2021.single.json",
    "train_coling2022": "https://huggingface.co/datasets/cardiffnlp/tweet_topic_single/raw/main/dataset/split_coling2022_temporal/train_2020.single.json",
}


def ensure_local_dataset_file(split_name: str, dataset_dir: str) -> str:
    if split_name not in RAW_SPLIT_URLS:
        supported_splits = ", ".join(sorted(RAW_SPLIT_URLS))
        raise ValueError(f"Unsupported split '{split_name}'. Supported splits: {supported_splits}")

    os.makedirs(dataset_dir, exist_ok=True)
    local_path = os.path.join(dataset_dir, f"{split_name}.jsonl")
    if os.path.exists(local_path):
        print(f"Using cached dataset file: {local_path}")
        return local_path

    url = RAW_SPLIT_URLS[split_name]
    print(f"Downloading {split_name} from {url}")
    urllib.request.urlretrieve(url, local_path)
    print(f"Saved dataset file to: {local_path}")
    return local_path


def load_tweet_topic_dataset(config: dict):
    dataset_dir = resolve_config_path(config, config["dataset"]["data_dir"])
    data_files = {
        config["dataset"]["train_split"]: ensure_local_dataset_file(config["dataset"]["train_split"], dataset_dir),
        config["dataset"]["validation_split"]: ensure_local_dataset_file(
            config["dataset"]["validation_split"], dataset_dir
        ),
        config["dataset"]["test_split"]: ensure_local_dataset_file(config["dataset"]["test_split"], dataset_dir),
    }
    return load_dataset("json", data_files=data_files)


def build_label_names(*splits) -> list[str]:
    label_map = {}
    for split in splits:
        for example in split:
            label_map[int(example["label"])] = example["label_name"]
    return [label_map[index] for index in sorted(label_map)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Transformer tweet topic classifier demo")
    parser.add_argument("--config", default="config.yaml")
    return parser.parse_args()


def save_checkpoint(
    checkpoint_path: str,
    model: TransformerTopicClassifier,
    vocab: Vocab,
    label_names: list[str],
    config: dict,
) -> None:
    checkpoint_dir = os.path.dirname(checkpoint_path)
    if checkpoint_dir:
        os.makedirs(checkpoint_dir, exist_ok=True)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "vocab_stoi": vocab.stoi,
        "vocab_itos": vocab.itos,
        "label_names": label_names,
        "model_config": {
            "d_model": config["model"]["d_model"],
            "nhead": config["model"]["nhead"],
            "num_layers": config["model"]["num_layers"],
            "ffn_dim": config["model"]["ffn_dim"],
            "dropout": config["model"]["dropout"],
            "max_length": config["model"]["max_length"],
        },
    }
    torch.save(checkpoint, checkpoint_path)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    set_seed(config["training"]["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Loading dataset: {config['dataset']['name']} ({config['dataset']['config']})")

    dataset = load_tweet_topic_dataset(config)
    train_split = maybe_limit_split(
        dataset[config["dataset"]["train_split"]],
        config["dataset"]["max_train_samples"],
        config["training"]["seed"],
    )
    validation_split = maybe_limit_split(
        dataset[config["dataset"]["validation_split"]],
        config["dataset"]["max_validation_samples"],
        config["training"]["seed"],
    )
    test_split = maybe_limit_split(
        dataset[config["dataset"]["test_split"]],
        config["dataset"]["max_test_samples"],
        config["training"]["seed"],
    )

    label_names = build_label_names(train_split, validation_split, test_split)
    print(f"Labels: {label_names}")
    print(
        f"Split sizes -> train: {len(train_split)}, validation: {len(validation_split)}, test: {len(test_split)}"
    )

    vocab = Vocab.build(
        texts=[example["text"] for example in train_split],
        min_freq=config["model"]["min_freq"],
        max_size=config["model"]["vocab_size"],
    )
    print(f"Built vocabulary with {len(vocab)} tokens")

    train_loader = build_dataloader(
        train_split, vocab, config["model"]["max_length"], config["training"]["batch_size"], shuffle=True
    )
    validation_loader = build_dataloader(
        validation_split, vocab, config["model"]["max_length"], config["training"]["batch_size"], shuffle=False
    )
    test_loader = build_dataloader(
        test_split, vocab, config["model"]["max_length"], config["training"]["batch_size"], shuffle=False
    )

    model = TransformerTopicClassifier(
        vocab_size=len(vocab),
        num_classes=len(label_names),
        pad_idx=vocab.pad_idx,
        d_model=config["model"]["d_model"],
        nhead=config["model"]["nhead"],
        num_layers=config["model"]["num_layers"],
        dim_feedforward=config["model"]["ffn_dim"],
        dropout=config["model"]["dropout"],
        max_len=config["model"]["max_length"],
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["learning_rate"])

    best_validation_accuracy = -1.0
    best_state = None

    for epoch in range(1, config["training"]["epochs"] + 1):
        print(f"\n{'=' * 60}")
        print(f"Epoch {epoch}/{config['training']['epochs']}")

        train_result = run_epoch(
            model=model,
            data_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            split_name="train",
            every_n_samples=config["training"]["print_every_samples"],
            label_names=label_names,
        )
        print(f"\nTrain      -> loss: {train_result.loss:.4f}, accuracy: {train_result.accuracy:.4f}")

        validation_result = run_epoch(
            model=model,
            data_loader=validation_loader,
            criterion=criterion,
            optimizer=None,
            device=device,
            split_name="validation",
            every_n_samples=config["training"]["print_every_samples"],
            label_names=label_names,
        )
        print(
            f"Validation -> loss: {validation_result.loss:.4f}, accuracy: {validation_result.accuracy:.4f}"
        )

        if validation_result.accuracy > best_validation_accuracy:
            best_validation_accuracy = validation_result.accuracy
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            print("Saved new best model based on validation accuracy.")

    if best_state is not None:
        model.load_state_dict(best_state)

    save_checkpoint(
        checkpoint_path=resolve_config_path(config, config["paths"]["checkpoint_path"]),
        model=model,
        vocab=vocab,
        label_names=label_names,
        config=config,
    )
    print(f"Saved model checkpoint to: {resolve_config_path(config, config['paths']['checkpoint_path'])}")

    print(f"\n{'=' * 60}")
    print("Final evaluation on the test split")
    test_result = run_epoch(
        model=model,
        data_loader=test_loader,
        criterion=criterion,
        optimizer=None,
        device=device,
        split_name="test",
        every_n_samples=config["training"]["print_every_samples"],
        label_names=label_names,
    )
    print(f"Test       -> loss: {test_result.loss:.4f}, accuracy: {test_result.accuracy:.4f}")

    confusion_matrix = build_confusion_matrix(
        gold_labels=test_result.gold_labels,
        predicted_labels=test_result.predicted_labels,
        num_classes=len(label_names),
    )
    print("\nConfusion matrix:")
    print(confusion_matrix)
    print_per_class_accuracy(confusion_matrix, label_names)
    save_confusion_matrix_figure(
        confusion_matrix=confusion_matrix,
        label_names=label_names,
        output_path=resolve_config_path(config, config["paths"]["confusion_matrix_path"]),
    )
    print(
        f"\nSaved confusion matrix JPEG to: "
        f"{resolve_config_path(config, config['paths']['confusion_matrix_path'])}"
    )


if __name__ == "__main__":
    main()

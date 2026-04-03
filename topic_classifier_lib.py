import math
import random
import re
from collections import Counter
from dataclasses import dataclass

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]")


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def simple_tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


class Vocab:
    def __init__(self, stoi: dict[str, int], itos: list[str]) -> None:
        self.stoi = stoi
        self.itos = itos
        self.pad_idx = stoi["<pad>"]
        self.unk_idx = stoi["<unk>"]

    @classmethod
    def build(cls, texts: list[str], min_freq: int = 2, max_size: int = 12000) -> "Vocab":
        counter = Counter()
        for text in texts:
            counter.update(simple_tokenize(text))

        stoi = {"<pad>": 0, "<unk>": 1}
        itos = ["<pad>", "<unk>"]

        most_common = counter.most_common(max(0, max_size - len(itos)))
        for token, freq in most_common:
            if freq < min_freq:
                continue
            if token not in stoi:
                stoi[token] = len(itos)
                itos.append(token)

        return cls(stoi=stoi, itos=itos)

    def encode(self, text: str, max_length: int) -> list[int]:
        tokens = simple_tokenize(text)[:max_length]
        return [self.stoi.get(token, self.unk_idx) for token in tokens]

    def __len__(self) -> int:
        return len(self.itos)


class TweetTopicDataset(Dataset):
    def __init__(self, hf_split, vocab: Vocab, max_length: int) -> None:
        self.examples = list(hf_split)
        self.vocab = vocab
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict:
        item = self.examples[index]
        input_ids = self.vocab.encode(item["text"], self.max_length)
        return {
            "text": item["text"],
            "input_ids": input_ids,
            "label": int(item["label"]),
            "label_name": item["label_name"],
        }


@dataclass
class Batch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor
    texts: list[str]
    label_names: list[str]


@dataclass
class EpochResult:
    loss: float
    accuracy: float
    gold_labels: list[int]
    predicted_labels: list[int]


def collate_batch(items: list[dict], pad_idx: int) -> Batch:
    max_len = max(len(item["input_ids"]) for item in items)
    max_len = max(max_len, 1)

    input_ids = []
    attention_mask = []
    labels = []
    texts = []
    label_names = []

    for item in items:
        ids = item["input_ids"]
        pad_length = max_len - len(ids)
        input_ids.append(ids + [pad_idx] * pad_length)
        attention_mask.append([1] * len(ids) + [0] * pad_length)
        labels.append(item["label"])
        texts.append(item["text"])
        label_names.append(item["label_name"])

    return Batch(
        input_ids=torch.tensor(input_ids, dtype=torch.long),
        attention_mask=torch.tensor(attention_mask, dtype=torch.bool),
        labels=torch.tensor(labels, dtype=torch.long),
        texts=texts,
        label_names=label_names,
    )


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class TransformerTopicClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        pad_idx: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        max_len: int = 128,
    ) -> None:
        super().__init__()
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.position = PositionalEncoding(d_model=d_model, max_len=max_len)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        x = self.embedding(input_ids) * math.sqrt(self.embedding.embedding_dim)
        x = self.position(x)
        padding_mask = ~attention_mask
        encoded = self.encoder(x, src_key_padding_mask=padding_mask)
        masked_encoded = encoded * attention_mask.unsqueeze(-1)
        pooled = masked_encoded.sum(dim=1) / attention_mask.sum(dim=1, keepdim=True).clamp(min=1)
        return self.classifier(self.dropout(pooled))


def build_dataloader(hf_split, vocab: Vocab, max_length: int, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = TweetTopicDataset(hf_split=hf_split, vocab=vocab, max_length=max_length)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=lambda items: collate_batch(items, pad_idx=vocab.pad_idx),
    )


def maybe_limit_split(split, limit: int | None, seed: int):
    if limit is None or limit >= len(split):
        return split
    return split.shuffle(seed=seed).select(range(limit))


def print_sample_predictions(
    split_name: str,
    seen_so_far: int,
    every_n_samples: int,
    texts: list[str],
    gold_ids: list[int],
    pred_ids: list[int],
    confidences: list[float],
    label_names: list[str],
) -> int:
    for text, gold_id, pred_id, confidence in zip(texts, gold_ids, pred_ids, confidences):
        seen_so_far += 1
        if seen_so_far % every_n_samples == 0:
            preview = text.replace("\n", " ")
            if len(preview) > 140:
                preview = preview[:137] + "..."
            print(f"\n[{split_name}] Sample #{seen_so_far}")
            print(f"tweet      : {preview}")
            print(f"gold label : {label_names[gold_id]}")
            print(f"prediction : {label_names[pred_id]}")
            print(f"confidence : {confidence:.4f}")
    return seen_so_far


def build_confusion_matrix(
    gold_labels: list[int],
    predicted_labels: list[int],
    num_classes: int,
) -> torch.Tensor:
    matrix = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    for gold_label, predicted_label in zip(gold_labels, predicted_labels):
        matrix[gold_label, predicted_label] += 1
    return matrix


def print_per_class_accuracy(confusion_matrix: torch.Tensor, label_names: list[str]) -> None:
    print("\nPer-class accuracy:")
    for class_index, class_name in enumerate(label_names):
        total_examples = confusion_matrix[class_index].sum().item()
        correct_examples = confusion_matrix[class_index, class_index].item()
        accuracy = correct_examples / total_examples if total_examples else 0.0
        print(f"{class_name:28s} -> {correct_examples:4d}/{total_examples:4d} = {accuracy:.4f}")


def save_confusion_matrix_figure(
    confusion_matrix: torch.Tensor,
    label_names: list[str],
    output_path: str,
) -> None:
    matrix = confusion_matrix.float().numpy()
    figure_width = max(8, len(label_names) * 1.8)
    figure_height = max(6, len(label_names) * 1.4)
    fig, ax = plt.subplots(figsize=(figure_width, figure_height))
    image = ax.imshow(matrix, cmap="Blues")
    plt.colorbar(image, ax=ax)
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(range(len(label_names)))
    ax.set_yticks(range(len(label_names)))
    ax.set_xticklabels(label_names, rotation=30, ha="right")
    ax.set_yticklabels(label_names)

    max_value = matrix.max() if matrix.size > 0 else 0.0
    threshold = max_value / 2 if max_value > 0 else 0.0
    for row_index in range(len(label_names)):
        for col_index in range(len(label_names)):
            value = int(matrix[row_index, col_index])
            text_color = "white" if value > threshold else "black"
            ax.text(col_index, row_index, str(value), ha="center", va="center", color=text_color)

    fig.tight_layout()
    fig.savefig(output_path, format="jpeg", dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    split_name: str,
    every_n_samples: int,
    label_names: list[str],
) -> EpochResult:
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    seen_samples = 0
    all_gold_labels = []
    all_predicted_labels = []

    for batch in data_loader:
        input_ids = batch.input_ids.to(device)
        attention_mask = batch.attention_mask.to(device)
        labels = batch.labels.to(device)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            logits = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()

        predictions = logits.argmax(dim=-1)
        probabilities = torch.softmax(logits, dim=-1)
        confidence = probabilities.gather(1, predictions.unsqueeze(1)).squeeze(1)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (predictions == labels).sum().item()
        total_examples += batch_size
        all_gold_labels.extend(labels.detach().cpu().tolist())
        all_predicted_labels.extend(predictions.detach().cpu().tolist())

        seen_samples = print_sample_predictions(
            split_name=split_name,
            seen_so_far=seen_samples,
            every_n_samples=every_n_samples,
            texts=batch.texts,
            gold_ids=labels.detach().cpu().tolist(),
            pred_ids=predictions.detach().cpu().tolist(),
            confidences=confidence.detach().cpu().tolist(),
            label_names=label_names,
        )

    avg_loss = total_loss / max(total_examples, 1)
    accuracy = total_correct / max(total_examples, 1)
    return EpochResult(
        loss=avg_loss,
        accuracy=accuracy,
        gold_labels=all_gold_labels,
        predicted_labels=all_predicted_labels,
    )


def make_single_item_batch(text: str, vocab: Vocab, max_length: int) -> Batch:
    input_ids = vocab.encode(text, max_length)
    item = {
        "text": text,
        "input_ids": input_ids,
        "label": 0,
        "label_name": "",
    }
    return collate_batch([item], pad_idx=vocab.pad_idx)


def predict_text(
    model: nn.Module,
    text: str,
    vocab: Vocab,
    label_names: list[str],
    max_length: int,
    device: torch.device,
) -> tuple[str, float, list[float]]:
    model.eval()
    batch = make_single_item_batch(text=text, vocab=vocab, max_length=max_length)
    with torch.no_grad():
        logits = model(
            input_ids=batch.input_ids.to(device),
            attention_mask=batch.attention_mask.to(device),
        )
        probabilities = torch.softmax(logits, dim=-1).squeeze(0).cpu()

    predicted_index = int(torch.argmax(probabilities).item())
    return (
        label_names[predicted_index],
        float(probabilities[predicted_index].item()),
        probabilities.tolist(),
    )

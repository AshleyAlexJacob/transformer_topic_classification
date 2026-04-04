from dataclasses import dataclass

import matplotlib.pyplot as plt
import torch
from torch import nn


@dataclass
class EpochResult:
    loss: float
    accuracy: float
    gold_labels: list[int]
    predicted_labels: list[int]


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
    data_loader,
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

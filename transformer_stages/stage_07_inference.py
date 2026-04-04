import torch

from .stage_03_dataset_and_batching import collate_batch
from .stage_05_model import TransformerTopicClassifier


def make_single_item_batch(text: str, vocab, max_length: int):
    input_ids = vocab.encode(text, max_length)
    item = {
        "text": text,
        "input_ids": input_ids,
        "label": 0,
        "label_name": "",
    }
    return collate_batch([item], pad_idx=vocab.pad_idx)


def predict_text(
    model: TransformerTopicClassifier,
    text: str,
    vocab,
    label_names: list[str],
    max_length: int,
    device,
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

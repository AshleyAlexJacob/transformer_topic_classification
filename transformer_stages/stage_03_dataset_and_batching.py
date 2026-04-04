from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, Dataset

from .stage_02_vocab import Vocab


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

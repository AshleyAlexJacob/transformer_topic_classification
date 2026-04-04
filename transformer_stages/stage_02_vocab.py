from collections import Counter

from .stage_01_tokenization import simple_tokenize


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

import math

import torch


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    A small teaching implementation of scaled dot-product attention.

    Shapes:
    - query: (num_queries, d_k)
    - key:   (num_keys, d_k)
    - value: (num_keys, d_v)
    """
    d_k = query.size(-1)

    # Step 1: Compare each query against every key.
    scores = query @ key.T

    # Step 2: Scale the scores so softmax does not become too sharp.
    scaled_scores = scores / math.sqrt(d_k)

    # Step 3: Convert scores into attention weights.
    attention_weights = torch.softmax(scaled_scores, dim=-1)

    # Step 4: Use the weights to build a weighted average of values.
    output = attention_weights @ value

    return output, attention_weights, scaled_scores


def main() -> None:
    torch.set_printoptions(precision=4, sci_mode=False)

    # We use tiny vectors so students can follow the arithmetic on screen.
    query = torch.tensor(
        [
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
        ]
    )

    key = torch.tensor(
        [
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 0.0],
        ]
    )

    value = torch.tensor(
        [
            [10.0, 0.0],
            [0.0, 10.0],
            [5.0, 5.0],
        ]
    )

    output, attention_weights, scaled_scores = scaled_dot_product_attention(
        query=query,
        key=key,
        value=value,
    )

    print("Query matrix:")
    print(query)
    print("\nKey matrix:")
    print(key)
    print("\nValue matrix:")
    print(value)

    print("\nRaw similarity scores = Q x K^T:")
    print(query @ key.T)

    print("\nScaled scores = scores / sqrt(d_k):")
    print(scaled_scores)

    print("\nAttention weights = softmax(scaled_scores):")
    print(attention_weights)

    print("\nFinal output = attention_weights x V:")
    print(output)

    print(
        "\nReading tip: each row in the attention-weight matrix shows how much a query "
        "looks at each key before combining the value vectors."
    )


if __name__ == "__main__":
    main()

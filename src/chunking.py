
def fixed_chunks(text: str, chunk_size: int = 300) -> list[str]:
    """
    Split text into fixed-size chunks based on words.
    """

    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i + chunk_size])

        if chunk:
            chunks.append(chunk)

    return chunks


def overlap_chunks(
    text: str,
    chunk_size: int = 300,
    overlap: int = 50
) -> list[str]:
    """
    Split text into chunks with overlapping words.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    words = text.split()
    chunks = []

    step = chunk_size - overlap

    for i in range(0, len(words), step):
        chunk = " ".join(words[i:i + chunk_size])

        if chunk:
            chunks.append(chunk)

    return chunks

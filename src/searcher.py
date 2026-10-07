"""Search: retrieve the indexed chunks that best match a question."""

import json
import bm25s
import os
from tqdm import tqdm
import Stemmer

from src.models import Chunk, MinimalSource
from src.models import RagDataset, MinimalSearchResults, StudentSearchResults


def load_chunks(file_path: str) -> list[Chunk]:
    """Load the chunks saved by the indexer, in their indexed order."""
    with open(file_path, "r", encoding="utf-8") as f:
        chunk_data = json.load(f)
    chunks = []
    for items in chunk_data:
        chunks.append(Chunk(**items))
    return chunks


def load_index(index_dir: str) -> bm25s.BM25:
    """Load the BM25 index saved by the indexer."""
    return bm25s.BM25.load(index_dir)


def search(
    query: str,
    chunks: list[Chunk],
    retriever: bm25s.BM25,
    k: int = 10
) -> list[MinimalSource]:
    """Retrieve the k chunks that best match a query with BM25.

    Args:
        query: Question to search for.
        chunks: The chunks the index was built from, in the same order.
        retriever: BM25 index over those chunks.
        k: Number of sources to retrieve.

    Returns:
        The location of the matching chunks, best match first.
    """
    k = min(k, len(chunks))
    stemmer = Stemmer.Stemmer("english")
    query_tokens = bm25s.tokenize([query], stemmer=stemmer, show_progress=False)
    results, scores = retriever.retrieve(query_tokens, k=k, show_progress=False)

    sources = []
    for idx, score in zip(results[0], scores[0]):
        if score <= 0:
            continue
        chunk = chunks[idx]
        sources.append(MinimalSource(
            file_path=chunk.file_path,
            first_character_index=chunk.first_character_index,
            last_character_index=chunk.last_character_index
        ))
    return sources


def search_dataset(
    dataset_path: str,
    save_directory: str,
    k: int = 10
) -> None:
    """Search every question of a dataset and save the results as JSON.

    The results are written to save_directory under the same file name as
    the dataset. A question whose search raises ValueError is saved with
    no retrieved sources.

    Args:
        dataset_path: Path to the JSON dataset of questions.
        save_directory: Directory the results file is written to.
        k: Number of sources to retrieve per question.
    """
    chunks = load_chunks("data/processed/chunks/chunk.json")
    retriever = load_index("data/processed/bm25_index")
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    dataset = RagDataset(**data)
    all_results = []
    for q in tqdm(dataset.rag_questions, desc="Searching"):
        try:
            sources = search(q.question, chunks, retriever, k=k)
        except ValueError:
            sources = []
        all_results.append(MinimalSearchResults(
            question_id=q.question_id,
            question=q.question,
            retrieved_sources=sources
        ))
    output = StudentSearchResults(
        search_results=all_results,
        k=k
    )
    os.makedirs(save_directory, exist_ok=True)
    filename = os.path.basename(dataset_path)
    save_path = os.path.join(save_directory, filename)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(output.model_dump(), f)
    print(f"Saved results to {save_path}")

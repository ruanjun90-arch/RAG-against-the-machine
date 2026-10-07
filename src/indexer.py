"""Indexing: chunk the files of a repository and build a BM25 index."""

import os
import json
import bm25s
from tqdm import tqdm
import Stemmer

from src.models import Chunk
from src.chunker import chunk_python, chunk_markdown


def collect_files(repo_path: str) -> list[str]:
    """Return the paths of all .py, .md and .txt files under repo_path."""
    file_paths: list[str] = []
    for dirpath, dirnames, filenames in os.walk(repo_path):
        for filename in filenames:
            if filename.endswith((".py", ".md", ".txt")):
                file_paths.append(os.path.join(dirpath, filename))
    return file_paths


def process_files(
    file_paths: list[str],
    repo_path: str,
    max_chunk_size: int = 2000
) -> list[Chunk]:
    """Read and chunk every file.

    Python files go through chunk_python, all other files through
    chunk_markdown. The content of each chunk is prefixed with a
    "File: <path>" line, so it is longer than its character span, which
    still refers to the original file. A file that cannot be read or
    chunked is reported and skipped.

    Args:
        file_paths: Paths of the files to process.
        repo_path: Currently unused; chunk paths are relative to the
            current working directory.
        max_chunk_size: Maximum number of characters per chunk, before
            the prefix is added.

    Returns:
        The chunks of all files.
    """
    all_chunks: list[Chunk] = []

    for file_path in tqdm(file_paths, desc="Processing files"):
        try:
            source_path = os.path.relpath(file_path)
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
            if file_path.endswith(".py"):
                chunks = chunk_python(
                    content,
                    source_path,
                    max_chunk_size
                )
            else:
                chunks = chunk_markdown(
                    content,
                    source_path,
                    max_chunk_size
                )
            chunks = [c for c in chunks if c.content.strip()]
            for chunk in chunks:
                chunk.content = f"File: {source_path}\n{chunk.content}"
            all_chunks.extend(chunks)
        except Exception as e:
            print(f"Warning: Failed to process {file_path}: {e}")
            continue
    return all_chunks


def build_bm25_index(chunks: list[Chunk]) -> bm25s.BM25:
    """Build a BM25 index over the stemmed content of the chunks.

    Args:
        chunks: Chunks to index. Result indices of the retriever are
            positions in this list.

    Returns:
        The indexed retriever.
    """
    corpus = [chunk.content for chunk in chunks]
    stemmer = Stemmer.Stemmer("english")
    corpus_tokens = bm25s.tokenize(corpus, stemmer=stemmer)
    retriever = bm25s.BM25()
    retriever.index(corpus_tokens)
    return retriever


def save_chunks(chunks: list[Chunk], save_dir: str) -> None:
    """Write the chunks to save_dir/chunk.json, creating the directory."""
    os.makedirs(save_dir, exist_ok=True)
    chunks_data = [chunk.model_dump() for chunk in chunks]
    with open(os.path.join(save_dir, "chunk.json"), "w", encoding="utf-8") as f:
        json.dump(chunks_data, f)


def save_index(retriever: bm25s.BM25, save_dir: str) -> None:
    """Save the BM25 index into save_dir, creating the directory."""
    os.makedirs(save_dir, exist_ok=True)
    retriever.save(save_dir)


def index(
    repo_path: str = "data/raw",
    max_chunk_size: int = 2000,
    output_dir: str = "data/processed"
) -> None:
    """Chunk a repository and save its chunks and BM25 index.

    The chunks go to output_dir/chunks/chunk.json and the index to
    output_dir/bm25_index.

    Args:
        repo_path: Directory whose files are indexed.
        max_chunk_size: Maximum number of characters per chunk.
        output_dir: Directory the chunks and the index are written to.
    """
    file_paths = collect_files(repo_path)
    chunks = process_files(
        file_paths,
        repo_path,
        max_chunk_size
    )
    retriever = build_bm25_index(chunks)
    save_chunks(chunks, os.path.join(output_dir, "chunks"))
    save_index(retriever, os.path.join(output_dir, "bm25_index"))


if __name__ == "__main__":
    index()

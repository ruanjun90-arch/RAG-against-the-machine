import os
import json
import bm25s
from tqdm import tqdm
import Stemmer

from student.models import Chunk
from student.chunker import chunk_python, chunk_markdown


def collect_files(repo_path: str) -> list[str]:
    file_paths: list[str] = []
    for dirpath, dirnames, filenames in os.walk(repo_path):
        for filename in filenames:
            if filename.endswith((".py", ".md")):
                file_paths.append(os.path.join(dirpath, filename))
    return file_paths


def process_files(
    file_paths: list[str],
    repo_path: str,
    max_chunk_size: int = 2000
) -> list[Chunk]:
    all_chunks: list[Chunk] = []

    for file_path in tqdm(file_paths, desc="Processing files"):
        try:
            relative_path = os.path.relpath(file_path, repo_path)
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
            if file_path.endswith(".py"):
                chunks = chunk_python(
                    content,
                    relative_path,
                    max_chunk_size
                )
            elif file_path.endswith(".md"):
                chunks = chunk_markdown(
                    content,
                    relative_path,
                    max_chunk_size
                )

            for chunk in chunks:
                chunk.content = f"File: {relative_path}\n{chunk.content}"
            all_chunks.extend(chunks)
        except Exception as e:
            print(f"Warning: Failed to process {file_path}: {e}")
            continue
    return all_chunks


def build_bm25_index(chunks: list[Chunk]) -> bm25s.BM25:
    corpus = [chunk.content for chunk in chunks]
    stemmer = Stemmer.Stemmer("english") 
    corpus_tokens = bm25s.tokenize(corpus, stemmer=stemmer)
    retriever = bm25s.BM25()
    retriever.index(corpus_tokens)
    return retriever


def save_chunks(chunks: list[Chunk], save_dir: str) -> None:
    os.makedirs(save_dir, exist_ok=True)
    chunks_data = [chunk.model_dump() for chunk in chunks]
    with open(os.path.join(save_dir, "chunk.json"), "w", encoding="utf-8") as f:
        json.dump(chunks_data, f)


def save_index(retriever: bm25s.BM25, save_dir: str) -> None:
    os.makedirs(save_dir, exist_ok=True)
    retriever.save(save_dir)


def index(
    repo_path: str = "data/raw/vllm-0.10.1",
    max_chunk_size: int = 2000,
    output_dir: str = "data/processed"
) -> None:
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

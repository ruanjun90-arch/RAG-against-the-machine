import fire


from src.indexer import index as run_index
from src.searcher import load_chunks, load_index
from src.searcher import search as run_search
from src.searcher import search_dataset as run_search_dataset
from src.evaluater import evaluate as run_evaluate
from src.answer import answer as run_answer
from src.answer import answer_dataset as run_answer_dataset


def _is_positive_int(value: object) -> bool:
    return isinstance(value, int) and value > 0


class RagPipeline:
    def index(self, max_chunk_size: int = 2000) -> None:
        if not _is_positive_int(max_chunk_size) or max_chunk_size > 2000:
            print("Error: max_chunk_size must be between 1 and 2000.")
            return
        try:
            run_index(max_chunk_size=max_chunk_size)
        except (OSError, ValueError) as e:
            print(f"Error: {e}")
        except Exception as e:
            print(f"Unexpected error ({type(e).__name__}: {e})")

    def search(self, query: str, k: int = 10) -> None:
        query = str(query).strip()
        if not query:
            print("Error: query must not be empty.")
            return
        if not _is_positive_int(k):
            print("Error: k must be a positive integer.")
            return
        try:
            chunks = load_chunks("data/processed/chunks/chunk.json")
            retriever = load_index("data/processed/bm25_index")
            results = run_search(query, chunks, retriever, k=k)
        except (OSError, ValueError) as e:
            print(f"Error: {e}")
            return
        except Exception as e:
            print(f"Unexpected error ({type(e).__name__}: {e})")
            return
        for r in results:
            print(r.model_dump())

    def search_dataset(
        self,
        dataset_path: str,
        save_directory: str,
        k: int = 10
    ) -> None:
        if not _is_positive_int(k):
            print("Error: k must be a positive integer.")
            return
        try:
            run_search_dataset(str(dataset_path), str(save_directory), k)
        except (OSError, ValueError) as e:
            print(f"Error: {e}")
        except Exception as e:
            print(f"Unexpected error ({type(e).__name__}: {e})")

    def answer(self, query: str, k: int = 10) -> None:
        query = str(query).strip()
        if not query:
            print("Error: query must not be empty.")
            return
        if not _is_positive_int(k):
            print("Error: k must be a positive integer.")
            return
        try:
            run_answer(query, k=k)
        except (OSError, ValueError) as e:
            print(f"Error: {e}")
        except Exception as e:
            print(f"Unexpected error ({type(e).__name__}: {e})")

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str
    ) -> None:
        try:
            run_answer_dataset(
                str(student_search_results_path),
                str(save_directory)
            )
        except (OSError, ValueError) as e:
            print(f"Error: {e}")
        except Exception as e:
            print(f"Unexpected error ({type(e).__name__}: {e})")

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str,
        k: int = 10,
        max_context_length: int = 2000
    ) -> None:
        if not _is_positive_int(k):
            print("Error: k must be a positive integer.")
            return
        if not _is_positive_int(max_context_length):
            print("Error: max_context_length must be a positive integer.")
            return
        try:
            run_evaluate(
                str(student_search_results_path),
                str(dataset_path),
                k,
                max_context_length
            )
        except (OSError, ValueError) as e:
            print(f"Error: {e}")
        except Exception as e:
            print(f"Unexpected error ({type(e).__name__}: {e})")


if __name__ == "__main__":
    try:
        fire.Fire(RagPipeline())
    except KeyboardInterrupt:
        print("\nInterrupted by user.")

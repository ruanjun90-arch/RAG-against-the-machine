import fire


from student.indexer import index as run_index
from student.searcher import load_chunks, load_index
from student.searcher import search as run_search
from student.searcher import search_dataset as run_search_dataset
from student.evaluater import evaluate as run_evaluate
from student.answer import answer as run_answer
from student.answer import answer_dataset as run_answer_dataset


class RagPipeline:
    def index(self, max_chunk_size: int = 2000) -> None:
        run_index(max_chunk_size=max_chunk_size)

    def search(self, query: str, k: int = 10) -> None:
        chunks = load_chunks("data/processed/chunks/chunk.json")
        retriever = load_index("data/processed/bm25_index")
        results = run_search(query, chunks, retriever, k=10)
        for r in results:
            print(r.model_dump())

    def search_dataset(
        self,
        dataset_path: str,
        save_directory: str,
        k: int = 10
    ) -> None:
        run_search_dataset(dataset_path, save_directory, k)

    def answer(self, query: str, k: int = 10) -> None:
        run_answer(query, k=k)

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str
    ) -> None:
        run_answer_dataset(student_search_results_path, save_directory)

    def evaluate(
        self,
        student_answer_path: str,
        dataset_path: str,
        k: int = 10,
        max_context_length: int = 2000
    ) -> None:
        run_evaluate(
            student_answer_path,
            dataset_path,
            k,
            max_context_length
        )


if __name__ == "__main__":
    fire.Fire(RagPipeline)

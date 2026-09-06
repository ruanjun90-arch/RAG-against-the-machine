import fire


from student.indexer import index as run_index


class RagPipeline:
    def index(self, max_chunk_size: int = 2000) -> None:
        run_index(max_chunk_size=max_chunk_size)

    def search(self, query: str, k: int = 10) -> None:
        print(f"TODO: searching '{query}' with k={k}")

    def search_dataset(
        self,
        dataset_path: str,
        save_directory: str,
        k: int = 10
    ) -> None:
        print(f"TODO: saving {save_directory} to {dataset_path}")

    def answer(self, query: str, k: int = 10) -> None:
        print(f"TODO: answering '{query}' with k={k}")

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str
    ) -> None:
        print(f"TODO: Saving {student_search_results_path} to {save_directory}")

    def evaluate(
        self,
        student_answer_path: str,
        dataset_path: str,
        k: int = 10,
        max_context_length: int = 2000
    ) -> None:
        print(f"TODO: evaluating {student_answer_path} with {max_context_length} tokens")


if __name__ == "__main__":
    fire.Fire(RagPipeline)

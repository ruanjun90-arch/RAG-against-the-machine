"""Evaluate search results against the expected sources of a dataset."""

import json


from src.models import StudentSearchResults, RagDataset, MinimalSource


def load_student_answer(file_path: str) -> StudentSearchResults:
    """Load a search results JSON file written by search_dataset."""
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return StudentSearchResults(**data)


def load_ground_truth(dataset_path: str) -> RagDataset:
    """Load a JSON dataset of questions and their expected sources."""
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return RagDataset(**data)


def paths_match(path_a: str, path_b: str) -> bool:
    """Return True if both paths are the same string."""
    return path_a == path_b


def compute_overlap(source_a: MinimalSource, source_b: MinimalSource) -> float:
    """Measure how much two sources overlap, as intersection over union.

    Args:
        source_a: First character span.
        source_b: Second character span.

    Returns:
        The length of the shared span divided by the length of the span
        covering both, between 0.0 and 1.0. It is 0.0 when the sources are
        in different files or do not overlap.
    """
    if not paths_match(source_a.file_path, source_b.file_path):
        return 0.0

    minimum_last = min(source_a.last_character_index, source_b.last_character_index)
    maximum_last = max(source_a.last_character_index, source_b.last_character_index)
    maximum_first = max(source_a.first_character_index, source_b.first_character_index)
    minimum_first = min(source_a.first_character_index, source_b.first_character_index)

    overlap = minimum_last - maximum_first

    if overlap <= 0:
        return 0.0

    union = maximum_last - minimum_first
    return overlap / union


def recall_at_k(
    retrieved: list[MinimalSource],
    correct: list[MinimalSource],
    k: int
) -> float:
    """Compute the share of expected sources found in the top k results.

    An expected source counts as found when at least one of the first k
    retrieved sources overlaps it with a score of 0.05 or more.

    Args:
        retrieved: Retrieved sources, best match first.
        correct: Expected sources.
        k: Number of retrieved sources taken into account.

    Returns:
        The recall between 0.0 and 1.0, or 0.0 when correct is empty.
    """
    top_k = retrieved[:k]

    found = 0
    for correct_source in correct:
        for retrieved_source in top_k:
            if compute_overlap(retrieved_source, correct_source) >= 0.05:
                found += 1
                break

    if len(correct) == 0:
        return 0.0

    return found / len(correct)


def evaluate(
    student_answer_path: str,
    dataset_path: str,
    k: int = 10,
    max_context_length: int = 2000
) -> None:
    """Print the average recall@1, 3, 5 and 10 of a search results file.

    Questions that are missing from the dataset, or that have no expected
    sources there, are left out of the averages.

    Args:
        student_answer_path: Path to a JSON file written by search_dataset.
        dataset_path: Path to the JSON dataset holding the expected
            sources.
        k: Currently unused; the cutoffs are fixed.
        max_context_length: Currently unused.
    """
    source_a = load_student_answer(student_answer_path)
    source_b = load_ground_truth(dataset_path)

    truth_map = {}
    for q in source_b.rag_questions:
        truth_map[q.question_id] = q

    print(f"Questions evaluated: {len(source_a.search_results)}")
    print("=====================================================")
    for k_value in [1, 3, 5, 10]:
        scores = []
        for result in source_a.search_results:
            correct = truth_map.get(result.question_id)
            if correct is None:
                continue
            if not hasattr(correct, "sources"):
                continue
            if correct is not None:
                score = recall_at_k(
                    result.retrieved_sources,
                    correct.sources,
                    k_value
                )
                scores.append(score)

        avg = sum(scores) / len(scores) if scores else 0.0
        print(f"Recall@{k_value} : {avg:.3f}")

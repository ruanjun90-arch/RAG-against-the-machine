"""Pydantic models shared by the indexing, search and evaluation steps."""

from pydantic import BaseModel, Field
import uuid
from typing import List


class MinimalSource(BaseModel):
    """A span of characters in a source file.

    Attributes:
        file_path: Path of the file.
        first_character_index: Offset of the first character of the span.
        last_character_index: Offset of the end of the span. Chunks made
            by this project use the offset just past the last character.
    """

    file_path: str
    first_character_index: int
    last_character_index: int


class Chunk(MinimalSource):
    """A source span together with its text.

    Attributes:
        content: Text of the chunk.
    """

    content: str


class UnansweredQuestion(BaseModel):
    """A question of a dataset, without its expected answer.

    Attributes:
        question_id: Unique identifier, a random UUID by default.
        question: Text of the question.
    """

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """A question of a dataset with its expected sources and answer.

    Attributes:
        sources: Spans that contain the answer.
        answer: Expected answer.
    """

    sources: List[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """A dataset of questions, answered or not.

    Attributes:
        rag_questions: Questions of the dataset.
    """

    rag_questions: List[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """The sources retrieved for one question.

    Attributes:
        question_id: Identifier of the question in the dataset.
        question: Text of the question.
        retrieved_sources: Retrieved sources, best match first.
    """

    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """The sources retrieved for one question and the generated answer.

    Attributes:
        answer: Answer generated from the retrieved sources.
    """

    answer: str


class StudentSearchResults(BaseModel):
    """Search results for a whole dataset.

    Attributes:
        search_results: Results of each question.
        k: Number of sources requested per question.
    """

    search_results: List[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """Search results and generated answers for a whole dataset.

    Attributes:
        search_results: Results and answer of each question.
        k: Number of sources requested per question.
    """

    search_results: List[MinimalAnswer]
    k: int

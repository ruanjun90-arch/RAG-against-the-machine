"""Answer generation: turn retrieved chunks into an answer with an LLM."""

from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm
from typing import Any
import json
import os
import torch


from src.models import StudentSearchResults, StudentSearchResultsAndAnswer, Chunk, MinimalSource, MinimalAnswer
from src.searcher import search, load_chunks, load_index


MODEL_NAME = "Qwen/Qwen3-0.6B"
MAX_CONTEXT_TOKENS = 1500


def get_device() -> str:
    """Return the best available torch device: "cuda", "mps" or "cpu"."""
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"


def load_model(model_name: str = MODEL_NAME) -> tuple[Any, Any]:
    """Load a causal language model and its tokenizer.

    Args:
        model_name: Hugging Face model identifier.

    Returns:
        The tokenizer and the model, the model being moved to the device
        chosen by get_device.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    device = get_device()
    print(f"Using device: {device}")
    model: Any = AutoModelForCausalLM.from_pretrained(model_name)
    model = model.to(device)
    return tokenizer, model


def build_prompt(
    question: str,
    context_chunks: list[str],
    tokenizer: Any
) -> str:
    """Build the chat prompt asking the model to answer from the context.

    Args:
        question: Question to answer.
        context_chunks: Texts of the chunks given as context.
        tokenizer: Tokenizer whose chat template formats the prompt.

    Returns:
        The prompt as text, ending with the generation prompt and with
        thinking disabled.
    """
    context = "\n\n---\n\n".join(context_chunks)
    message = [
        {
            "role": "user",
            "content": (
                "You are a helpful assistant that answers questions "
                "about the vLLM project based on the provided context.\n\n"
                "Context:\n"
                f"{context}\n\n"
                f"Question: {question}\n\n"
                "Answer the question based ONLY on the context above. "
                "Be concise and accurate with complete sentence."
            )
        }
    ]

    prompt = tokenizer.apply_chat_template(
        message,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )
    return str(prompt)


def get_context_from_sources(
    sources: list[MinimalSource],
    chunks: list[Chunk]
) -> list[str]:
    """Look up the text of each retrieved source among the indexed chunks.

    Args:
        sources: Retrieved sources, best match first.
        chunks: All indexed chunks.

    Returns:
        The content of the chunk matching each source exactly (same file
        and same character span), in the order of sources. Sources
        without a matching chunk are skipped.
    """
    context_chunks: list[str] = []
    for source in sources:
        for chunk in chunks:
            if (chunk.file_path == source.file_path
                    and chunk.first_character_index == source.first_character_index
                    and chunk.last_character_index == source.last_character_index):
                context_chunks.append(chunk.content)
                break
    return context_chunks


def select_context(
    context_chunks: list[str],
    tokenizer: Any,
    max_tockens: int = MAX_CONTEXT_TOKENS
) -> list[str]:
    """Keep the leading chunks that fit in the context token budget.

    Args:
        context_chunks: Chunk texts, best match first.
        tokenizer: Tokenizer used to count tokens.
        max_tockens: Maximum total number of tokens to keep.

    Returns:
        The longest prefix of context_chunks within the budget. Selection
        stops at the first chunk that does not fit, so later chunks are
        dropped even if they are smaller.
    """
    selected: list[str] = []
    used = 0
    for chunk in context_chunks:
        n_tokens = len(tokenizer.encode(chunk, add_special_tokens=False))
        if used + n_tokens > max_tockens:
            break
        selected.append(chunk)
        used += n_tokens
    return selected


def generate_answer(
    question: str,
    context_chunks: list[str],
    tokenizer: Any,
    model: Any
) -> str:
    """Generate an answer to a question from retrieved chunks.

    The context is first reduced with select_context. Decoding is greedy,
    with the prompt truncated to 2048 tokens and at most 200 new tokens.

    Args:
        question: Question to answer.
        context_chunks: Chunk texts, best match first.
        tokenizer: Tokenizer of the model.
        model: Causal language model used for generation.

    Returns:
        The generated answer, or a fixed fallback sentence when no chunk
        fits in the context budget.
    """
    context_chunks = select_context(context_chunks, tokenizer)
    if not context_chunks:
        return "No relevant context was found to answer this question."
    prompt = build_prompt(question, context_chunks, tokenizer)
    input_ids = tokenizer.encode(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=2048
    )
    input_ids = input_ids.to(model.device)
    outputs = model.generate(
        input_ids,
        max_new_tokens=200,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
        repetition_penalty=1.2
    )
    input_length = len(input_ids[0])
    generated_ids = outputs[0][input_length:]
    answer = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return str(answer).strip()


def answer(question: str, k: int = 10) -> None:
    """Search the index for a question and print a generated answer.

    Args:
        question: Question to answer.
        k: Number of sources to retrieve as context.
    """
    chunks = load_chunks("data/processed/chunks/chunk.json")
    retriever = load_index("data/processed/bm25_index")

    sources = search(question, chunks, retriever, k=k)
    context_chunks = get_context_from_sources(sources, chunks)

    tokenizer, model = load_model()
    answer_text = generate_answer(question, context_chunks, tokenizer, model)
    print(f"\nAnswer: {answer_text}")


def answer_dataset(
    student_search_results_path: str,
    save_directory: str
) -> None:
    """Answer every question of a search results file and save the output.

    The output keeps the questions, their retrieved sources and k, adds an
    answer to each question, and is written to save_directory under the
    same file name as the input. A question whose generation fails gets a
    fixed fallback answer instead of aborting the run.

    Args:
        student_search_results_path: Path to a JSON file written by
            search_dataset.
        save_directory: Directory the answers file is written to.
    """
    with open(student_search_results_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    search_data = StudentSearchResults(**data)

    chunks = load_chunks("data/processed/chunks/chunk.json")
    tokenizer, model = load_model()

    answered_results: list[MinimalAnswer] = []
    for result in tqdm(search_data.search_results, desc="Answering"):
        context = get_context_from_sources(result.retrieved_sources, chunks)
        try:
            text = generate_answer(result.question, context, tokenizer, model)
        except Exception as e:
            print(f"Warning: {e}")
            text = "Unable to generate answer."

        answered_results.append(MinimalAnswer(
            question_id=result.question_id,
            question=result.question,
            retrieved_sources=result.retrieved_sources,
            answer=text
        ))

    output = StudentSearchResultsAndAnswer(
        search_results=answered_results,
        k=search_data.k
    )
    os.makedirs(save_directory, exist_ok=True)
    file_name = os.path.basename(student_search_results_path)
    save_path = os.path.join(save_directory, file_name)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(output.model_dump(), f)
    print(f"Saved to {save_path}")

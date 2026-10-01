from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm
import json
import os
import torch


from student.models import StudentSearchResults, StudentSearchResultsAndAnswer, Chunk, MinimalSource, MinimalAnswer
from student.searcher import search, load_chunks, load_index


MODEL_NAME = "Qwen/Qwen3-0.6B"


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"


def load_model() -> tuple[AutoTokenizer, AutoModelForCausalLM]:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    device = get_device()
    print(f"Using device: {device}")
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    model = model.to(device)
    return tokenizer, model


def build_prompt(
    question: str,
    context_chunks: list[str],
    tokenizer: AutoTokenizer
) -> str:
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
                "Be concise and accurate."
            )
        }
    ]

    prompt = tokenizer.apply_chat_template(
        message,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )
    return prompt


def get_context_from_sources(
    sources: list[MinimalSource],
    chunks: list[Chunk]
) -> list[str]:
    context_chunks: list[str] = []
    for source in sources:
        for chunk in chunks:
            if (chunk.file_path == source.file_path
                    and chunk.first_character_index == source.first_character_index
                    and chunk.last_character_index == source.last_character_index):
                context_chunks.append(chunk.content)
                break
    return context_chunks


def generate_answer(
    question: str,
    context_chunks: list[str],
    tokenizer: AutoTokenizer,
    model: AutoModelForCausalLM
) -> str:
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
        max_new_tokens=128,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
        repetition_penalty=1.2
    )
    input_length = len(input_ids[0])
    generated_ids = outputs[0][input_length:]
    answer = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return answer.strip()


def answer(question: str, k: int = 10) -> None:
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

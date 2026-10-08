*This project has been created as part of the 42 curriculum by juruan.*

# RAG against the machine

## Description

A language model only knows what it saw during training. This project builds a
Retrieval-Augmented Generation (RAG) system that lets a small local model answer questions about a codebase it has never seen: the [vLLM](https://github.com/vllm-project/vllm) 0.10.1 repository.

The system does four things:

1. **Index**: split every Python, Markdown and text file of the repository into chunks and build a BM25 index over them.
2. **Retrieve**: return the `k` chunks that best match a question, each as a file path and a character range.
3. **Generate**: give the retrieved chunks to `Qwen/Qwen3-0.6B` and let it write an answer grounded in them.
4. **Evaluate**: measure retrieval quality with recall@k against a dataset of questions with known sources.

On the public datasets it reaches **0.85 recall@5 on docs questions** and **0.61 on code questions**(required: 0.80 and 0.50). Indexing the whole
repository takes about 3 seconds.

## Instructions

### Requirements

- Python 3.10 or later
- [uv](https://docs.astral.sh/uv/)
- `bm25s`
- `pystemmer`
- `pydantic`
- `fire`
- `tqdm`
- `transformers`
- `torch`

### Installation

```sh
make install        # runs `uv sync`
```

The data is not part of the repository. Before running anything, place it as
follows:

```
data/
├── raw/vllm-0.10.1/              the vLLM repository to index
└── datasets/
    ├── UnansweredQuestions/      questions only
    └── AnsweredQuestions/        questions with expected sources and answers
```

All commands must be run from the repository root, because the file pathsstored in the index are relative to it (`data/raw/vllm-0.10.1/...`).

### Makefile rules

| Rule | What it does |
| --- | --- |
| `make install` | Install the dependencies with `uv sync` |
| `make run` | Build the index (`uv run python -m src index`) |
| `make debug` | Start the CLI under `pdb` |
| `make clean` | Remove the virtual environment and caches |
| `make lint` | Run `flake8` and `mypy` with the flags required by the subject |
| `make lint-strict` | Run `flake8` and `mypy --strict` |

On 42 campus machines, where `/goinfre/$USER` exists, the Makefile stores the
uv and Hugging Face caches there so they do not fill the home directory.

### Commands

Every command is run as `uv run python -m src <command> [options]`.

| Command | Options | Purpose |
| --- | --- | --- |
| `index` | `--max_chunk_size` (default 2000, max 2000) | Chunk `data/raw/` and build the index under `data/processed/` |
| `search <query>` | `--k` (default 10) | Print the top-k sources for one question |
| `search_dataset` | `--dataset_path`, `--save_directory`, `--k` | Search every question of a dataset and write a `StudentSearchResults` JSON file |
| `answer <query>` | `--k` (default 10) | Retrieve context and print a generated answer |
| `answer_dataset` | `--student_search_results_path`, `--save_directory` | Answer every question of a search results file and write a `StudentSearchResultsAndAnswer` JSON file |
| `evaluate` | `--student_search_results_path`, `--dataset_path` | Print recall@1, 3, 5 and 10 against a ground-truth dataset |

## Example usage

Build the index once:

```sh
uv run python -m src index --max_chunk_size 2000
```

Search for a single question:

```sh
uv run python -m src search "How to configure the OpenAI server?" --k 3
```

```
{'file_path': 'data/raw/vllm-0.10.1/docs/deployment/frameworks/helm.md', 'first_character_index': 3591, 'last_character_index': 5591}
{'file_path': 'data/raw/vllm-0.10.1/docs/configuration/serve_args.md', 'first_character_index': 0, 'last_character_index': 93}
{'file_path': 'data/raw/vllm-0.10.1/examples/online_serving/openai_chat_completion_client_with_tools_required.py', 'first_character_index': 107, 'last_character_index': 566}
```

Search a whole dataset. The output file takes the name of the dataset, so the
save directory should be scoped by dataset to avoid overwriting results:

```sh
uv run python -m src search_dataset \
    --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
    --k 10 \
    --save_directory data/output/search_results/UnansweredQuestions
```

Evaluate the results with the project's own metric:

```sh
uv run python -m src evaluate \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
```

Or with the official moulinette:

```sh
./moulinette evaluate_student_search_results \
    data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    data/datasets/AnsweredQuestions/dataset_docs_public.json \
    --k 10 --max_context_length 2000
```

Answer a single question, then a whole dataset:

```sh
uv run python -m src answer "How to configure the OpenAI server?" --k 5

uv run python -m src answer_dataset \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

## System architecture

```
data/raw/ ──> chunker ──> indexer ──> data/processed/
                                        ├── chunks/chunk.json
                                        └── bm25_index/
                                              │
question ──────────────> searcher <───────────┘
                             │
                             ├──> evaluater ──> recall@k
                             │
                             └──> answer (Qwen3-0.6B) ──> answer
```

| Module | Role |
| --- | --- |
| [src/\_\_main\_\_.py](src/__main__.py) | The Fire CLI. Validates arguments and turns every error into a message, so no command ends in a traceback. |
| [src/chunker.py](src/chunker.py) | Splits one file into chunks that remember their character offsets. |
| [src/indexer.py](src/indexer.py) | Walks the repository, chunks each file, builds the BM25 index and saves both. |
| [src/searcher.py](src/searcher.py) | Loads the index and returns the best chunks for a question or for a dataset. |
| [src/answer.py](src/answer.py) | Selects context within a token budget, builds the prompt and generates the answer. |
| [src/evaluater.py](src/evaluater.py) | Computes recall@k from the overlap between retrieved and expected sources. |
| [src/models.py](src/models.py) | The pydantic models exchanged between the stages. |

The stages only communicate through files. `index` writes the chunks and the index `search_dataset` reads them and writes search results; `answer_dataset` and `evaluate` read those search results. Each stage can therefore be run and checked on its own.

## Chunking strategy

Every chunk keeps the path of its file and the offsets of its first and last
character, and never spans more than `max_chunk_size` characters. Two
strategies are used, depending on the file type.

**Python files** are parsed with the `ast` module, so chunks follow the
structure of the code:

1. Each top-level statement (function, class, import, assignment) is a chunk.
2. A class that is too long is split into the statements of its body, usually
   one chunk per method.
3. Anything that is still too long is cut into fixed-size pieces.
4. Neighbouring chunks are then merged for as long as the merged span fits in
   the limit. This groups imports, constants and short functions that would be
   too small to match anything on their own.

A file that does not parse is simply cut into fixed-size pieces.

**Markdown and text files** are split along their headings:

1. The text is cut before every heading of level 1 to 4, so a chunk is one section with its title.
2. A section that is too long is cut again before each line starting with `##`.
3. Anything that is still too long is cut into fixed-size pieces.

Chunks that contain only whitespace are dropped. With the default size of 2000.

## Retrieval method

Retrieval is lexical and uses **BM25**, through the [bm25s](https://github.com/xhluca/bm25s) library.

- **Indexed text.** Each chunk is indexed with a first line
  `File: <path>` followed by its content. The words of the path (`lora`, `openai`, `serving`) often describe the topic better than the chunk itself, and this makes them searchable.
- **Tokenisation.** Chunks and questions go through the same tokeniser, with English stop words removed and an English Snowball stemmer(`PyStemmer`). "configuring", "configured" and "configure" therefore match each other.
- **Ranking.** BM25 scores every chunk against the question. It rewards chunks where the question's words appear often, gives more weight to rare words, and normalises by chunk length so long chunks are not favoured. The `k` chunks with the highest scores are returned in decreasing order.
- **Filtering.** Chunks with a score of zero share no word with the question and are discarded. A nonsensical query returns no result instead of `k` arbitrary chunks.

## Performance analysis

Measured on the public datasets (100 docs questions, 99 code questions) with the default chunk size of 2000, using the project's `evaluate` metric:

| Dataset | Recall@1 | Recall@3 | Recall@5 | Recall@10 | Required recall@5 |
| --- | --- | --- | --- | --- | --- |
| Docs | 0.590 | 0.790 | **0.850** | 0.920 | 0.80 |
| Code | 0.354 | 0.545 | **0.606** | 0.657 | 0.50 |

Speed, measured on an Apple M4 laptop:

| Requirement | Limit | Measured |
| --- | --- | --- |
| Indexing the whole corpus | 5 minutes | about 3 seconds |
| Retrieval for 200 questions | 90 seconds | under 0.1 second for the 199 public questions, plus 0.1 second to load the index |

These timings exclude the start-up of the Python interpreter and its imports.

### Effect of the chunk size

| `max_chunk_size` | Chunks | Docs recall@5 | Code recall@5 |
| --- | --- | --- | --- |
| 2000 | 13,877 | **0.850** | 0.606 |
| 1500 | 17,791 | 0.830 | **0.616** |
| 1000 | 25,163 | 0.770 | **0.616** |
| 500 | 46,410 | 0.790 | 0.556 |

Docs questions benefit from large chunks: a whole section stays together with its heading, and the answer is rarely split across two chunks. Code questions are almost insensitive to the size between 1000 and 2000, because most chunks are functions or methods that are already shorter than the limit. At 500, functions start to be cut in the middle and both scores drop. The default of 2000 is kept because it gives the best docs score at no real cost for code.

Code questions are harder than docs questions for a lexical method. A question written in plain English often shares few words with the code that answers it, and the same identifiers appear in many files (source, tests, examples), which compete for the top ranks.

## Design decisions

- **BM25 rather than TF-IDF.** BM25 limits the effect of a word repeated many times and normalises by chunk length. Both matter here, since chunk lengths range from a few characters to 2000.
- **`bm25s` rather than a hand-written index.** It stores scores in sparse matrices, which is why indexing takes seconds and a query takes well under a millisecond.
- **Structure-aware chunking.** Cutting along functions, classes and headings keeps each chunk about one thing, which helps both BM25 and the model that reads the chunk afterwards.
- **Offsets always refer to the original file.** The `File:` line is added to the indexed text only, after the offsets are computed, so the reported character ranges match the files on disk.
- **A token budget for the context.** Retrieved chunks are added in ranking order until 1500 tokens are used. The prompt, question and answer then fit comfortably in what a 0.6B model handles well.
- **Deterministic generation.** Answers are generated without sampling, with thinking disabled, a repetition penalty of 1.2 and at most 200 new tokens. The same question always gives the same answer, and the small model is less likely to loop.
- **A prompt that restricts the model to the context.** The model is told to answer only from the provided context. When no chunk is retrieved, no model call is made and a fixed sentence says that no context was found.
- **Errors never reach the user as tracebacks.** The CLI checks its arguments(empty query, `k` of zero or negative, chunk size out of range) and catches missing files and malformed JSON, printing one line of explanation instead.

## Challenges faced

- **File paths must match the reference exactly.** The grader compares paths verbatim, so a result whose path has a different prefix never counts, even when the character range is right. Paths are now stored relative to the project root, as `data/raw/vllm-0.10.1/...`.
- **Low recall on code.** Chunking one statement at a time produced thousands
  of tiny chunks (single imports, one-line constants) that polluted the
  ranking. Merging neighbouring chunks up to the size limit, indexing `.txt`
  files and adding the file path to the indexed text brought code recall@5 to
  0.61 and docs recall@5 to 0.85.
- **Results with a score of zero.** BM25 always returns `k` results, even when nothing matches. A query made of unknown words returned arbitrary chunks, which then became the context of a made-up answer. Zero-score results are now filtered out, and whitespace-only chunks are no longer indexed.
- **Keeping character offsets correct.** `ast` reports line numbers, not character positions. A table of line start offsets is built for each file to convert them, and every later step (splitting, merging) works on offsets into the original text.
- **A small model.** `Qwen3-0.6B` drifts or repeats itself when given too much context. The context is therefore limited to 1500 tokens, thinking is disabled and a repetition penalty is applied.
- **Disk space on campus machines.** PyTorch and the model weights take several gigabytes. The Makefile redirects the uv and Hugging Face caches to `/goinfre` when it exists.

## Resources

### References

- Lewis et al., [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) (2020), the paper that introduced RAG
- Robertson and Zaragoza, [The Probabilistic Relevance Framework: BM25 and Beyond](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf) (2009)
- [Okapi BM25](https://en.wikipedia.org/wiki/Okapi_BM25) on Wikipedia
- [bm25s](https://github.com/xhluca/bm25s) and its paper, [BM25S: Orders of magnitude faster lexical search via eager sparse scoring](https://arxiv.org/abs/2407.03618)
- [PyStemmer](https://github.com/snowballstem/pystemmer) and the [Snowball](https://snowballstem.org/) stemming algorithms
- Python [`ast`](https://docs.python.org/3/library/ast.html) module documentation
- [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) model card
- Hugging Face Transformers, [chat templates](https://huggingface.co/docs/transformers/chat_templating) and [text generation](https://huggingface.co/docs/transformers/main_classes/text_generation)
- [Python Fire](https://github.com/google/python-fire), [pydantic](https://docs.pydantic.dev/) and [uv](https://docs.astral.sh/uv/) documentation
- [vLLM](https://github.com/vllm-project/vllm), the indexed codebase

### Use of AI

AI was used for the following tasks:

- **Learning new concepts**: explaining tools and notions that were new to the author, such as Python Fire and BM25.
- **Testing**: finding and testing edge cases (empty or nonsensical queries, invalid `k`, missing files, malformed JSON).
- **Debugging**: helping to locate and understand bugs.
- **Docstrings**: writing the docstrings of `src/` from the existing code.
- **README**: writing this document from an outline provided by the author.

Everything generated by AI has been read and approved by the author.

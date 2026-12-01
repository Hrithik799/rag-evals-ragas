# rag-evals-ragas

RAG pipeline over the "Attention Is All You Need" paper, with **Ragas** evaluation and **LangSmith** tracing. The point of the project is the eval loop: change one retrieval parameter (chunk size), re-score, and compare.

## Pipeline

```
PDF -> pages -> chunks -> embeddings -> Chroma
                                          |
question -> retriever (top-k) -> prompt -> Gemini -> answer + contexts
                                                        |
                                    Ragas (LLM judge) -> 4 metrics
```

## Stack

| Layer | Choice |
|---|---|
| Orchestration | LangChain |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (local) |
| Vector store | Chroma (local, persisted per config) |
| Generator | Gemini (`gemini-flash-lite-latest` for the compared runs) |
| Judge | Gemini (`gemini-flash-lite-latest`) via Ragas |
| Evaluation | Ragas: faithfulness, answer relevancy, context precision, context recall |
| Tracing | LangSmith (`@traceable` on the pipeline) |

## Experiment

One variable changed: chunk size / overlap. Retrieval `k=4` in both configs. 12 hand-written question / reference-answer pairs in `eval_set.json`.

| Config | Chunks | Faithfulness | Answer relevancy | Context precision | Context recall |
|---|---|---|---|---|---|
| chunk 1000 / overlap 200 | 52 | 0.979 | 0.846 | 0.80 (0.817 on all 12) | 0.917 |
| chunk 500 / overlap 100 | 103 | 0.988 | 0.834 | 0.67 | 0.917 |

Context precision is compared on the 11 questions scored successfully in both runs; one `cs500` score was lost to a judge timeout (NaN) and excluded. Raw per-question scores are in `results/`.

### Findings

- **Smaller chunks lowered context precision** (about 0.80 to 0.67). With `k=4`, 500-character chunks give the LLM half as much text per slot, so more of the retrieved set is fragments that don't help.
- **Recall was unchanged in aggregate, but the failures swapped.** The 1000-char index missed the positional-encoding question; the 500-char index retrieved it. The 500-char index lost the parameter-count question (likely stored in a table that small chunks split; not verified).
- **Faithfulness and answer relevancy did not meaningfully differ**, so generation quality was stable and the differences come from retrieval.
- For this document and `k=4`, **1000 / 200 is the better default**.

### Limitations

- Only 12 questions. Per-question swings are large, so treat the deltas as indicative, not conclusive.
- Generator and judge are the same lite model, which tends to inflate faithfulness and relevancy. Absolute numbers are not objective; the comparison between configs uses the same bias on both sides.
- The judge is non-deterministic: re-scoring identical retrieval inputs moved context precision by about 0.04.
- A larger `k` for the 500-char config was not tested, so this does not show that small chunks are worse in general.

## Run it

Python 3.12 (3.14 lacks wheels for some Ragas dependencies).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create `.env` (git-ignored):

```
GOOGLE_API_KEY=...
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=...
LANGSMITH_PROJECT=rag-evals-ragas
```

Download the paper and build both indexes:

```powershell
mkdir data
Invoke-WebRequest -Uri "https://arxiv.org/pdf/1706.03762" -OutFile "data\attention.pdf"
python ingest.py
python ingest.py --chunk-size 500 --chunk-overlap 100
```

Ask a question (traced in LangSmith):

```powershell
python rag.py --q "How many attention heads does the base Transformer use?"
```

Generate outputs, score, compare:

```powershell
$env:GEMINI_MODEL="gemini-flash-lite-latest"
python build_outputs.py --persist-dir chroma_db/cs1000_co200 --out results/outputs_cs1000.json
python build_outputs.py --persist-dir chroma_db/cs500_co100 --out results/outputs_cs500.json
python score.py --inp results/outputs_cs1000.json --tag cs1000
python score.py --inp results/outputs_cs500.json --tag cs500
python compare.py
```

The Gemini free tier is rate-limited; `score.py` runs with a single worker and generous retries, so scoring takes several minutes per config.

## Files

| File | Purpose |
|---|---|
| `ingest.py` | Load PDF, chunk, embed, persist to Chroma (chunk size and overlap are CLI args) |
| `rag.py` | Retrieval + generation chain, traced with LangSmith |
| `eval_set.json` | Question / reference-answer pairs |
| `build_outputs.py` | Run the pipeline over the eval set and save answers and contexts |
| `score.py` | Ragas scoring, writes per-question CSV and summary JSON |
| `compare.py` | Paired comparison of two scored configs |
| `results/` | Outputs, per-question scores and summaries for both configs |

## Next steps

- Re-score with a stronger judge model and a larger eval set.
- Test `k=8` on the 500-char index to separate chunk size from context budget.
- Add a reranker or hybrid (BM25 + vector) retrieval and measure the precision change.
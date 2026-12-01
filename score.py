import os
import json
import argparse
from dotenv import load_dotenv

load_dotenv()

from ragas import evaluate, EvaluationDataset
from ragas.metrics import (
    Faithfulness,
    ResponseRelevancy,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.run_config import RunConfig
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings

p = argparse.ArgumentParser()
p.add_argument("--inp", default="eval_outputs.json")
p.add_argument("--tag", default="baseline")
p.add_argument("--limit", type=int, default=None)
args = p.parse_args()

with open(args.inp, encoding="utf-8") as f:
    rows = json.load(f) 
    if args.limit:
        rows = rows[: args.limit]

dataset = EvaluationDataset.from_list([
    {
        "user_input": r["question"],
        "retrieved_contexts": r["contexts"],
        "response": r["answer"],
        "reference": r["ground_truth"],
    }
    for r in rows
])

judge = LangchainLLMWrapper(
    ChatGoogleGenerativeAI(
        model=os.getenv("JUDGE_MODEL", "gemini-flash-lite-latest"), temperature=0
    )
)
emb = LangchainEmbeddingsWrapper(
    HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
)

metrics = [
    Faithfulness(),
    ResponseRelevancy(strictness=1),  # Gemini doesn't support n>1 generations
    LLMContextPrecisionWithReference(),
    LLMContextRecall(),
]

result = evaluate(
    dataset=dataset,
    metrics=metrics,
    llm=judge,
    embeddings=emb,
    run_config=RunConfig(max_workers=1, timeout=300, max_retries=6),
)

df = result.to_pandas()
os.makedirs("results", exist_ok=True)
df.to_csv(f"results/{args.tag}_scores.csv", index=False)

summary = df.mean(numeric_only=True).round(3).to_dict()
with open(f"results/{args.tag}_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\n=== Ragas summary:", args.tag, "===")
for k, v in summary.items():
    print(f"{k:45s} {v}")


print("\nNaN count per metric (should all be 0):")
print(df.select_dtypes("number").isna().sum().to_string())
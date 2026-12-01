import os
import argparse
from dotenv import load_dotenv

load_dotenv()

from langsmith import traceable
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You answer questions about a research paper. Use ONLY the context below. "
     "If the answer is not in the context, say: "
     "\"I don't know based on the provided context.\"\n\nContext:\n{context}"),
    ("human", "{question}"),
])


def build_rag(persist_dir="chroma_db/cs1000_co200", k=4):
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    vectorstore = Chroma(
        collection_name="attention",
        persist_directory=persist_dir,
        embedding_function=embeddings,
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    llm = ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0)
    chain = PROMPT | llm | StrOutputParser()

    @traceable(name="rag_pipeline")
    def ask(question: str) -> dict:
        docs = retriever.invoke(question)
        context = "\n\n".join(d.page_content for d in docs)
        answer = chain.invoke({"context": context, "question": question})
        return {
            "answer": answer,
            "contexts": [d.page_content for d in docs],
            "pages": [d.metadata.get("page") for d in docs],
        }

    return ask


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--q", required=True)
    p.add_argument("--persist-dir", default="chroma_db/cs1000_co200")
    p.add_argument("--k", type=int, default=4)
    args = p.parse_args()

    ask = build_rag(args.persist_dir, args.k)
    out = ask(args.q)
    print("\nQ:", args.q)
    print("A:", out["answer"])
    print("Source pages:", out["pages"])
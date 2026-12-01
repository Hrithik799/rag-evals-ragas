import argparse
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

load_dotenv()

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pdf", default="data/attention.pdf")
    p.add_argument("--chunk-size", type=int, default=1000)
    p.add_argument("--chunk-overlap", type=int, default=200)
    args = p.parse_args()

    pages = PyPDFLoader(args.pdf).load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap
    )
    chunks = splitter.split_documents(pages)

    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    persist_dir = f"chroma_db/cs{args.chunk_size}_co{args.chunk_overlap}"
    Chroma.from_documents(
        chunks,
        embeddings,
        collection_name="attention",
        persist_directory=persist_dir,
    )

    print(f"Pages loaded : {len(pages)}")
    print(f"Chunks       : {len(chunks)}")
    print(f"Persisted to : {persist_dir}")


if __name__ == "__main__":
    main()
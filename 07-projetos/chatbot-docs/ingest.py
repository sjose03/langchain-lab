"""
Ingestao de documentos para o chatbot RAG.

Uso: uv run python 07-projetos/chatbot-docs/ingest.py
"""
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv
import os

load_dotenv()

DOCS_DIR = os.path.join(os.path.dirname(__file__), "docs")
CHROMA_DIR = os.path.join(os.path.dirname(__file__), "chroma_db")

def ingest():
    print(f"Carregando documentos de {DOCS_DIR}...")
    loader = DirectoryLoader(DOCS_DIR, glob="**/*.txt", loader_cls=TextLoader)
    docs = loader.load()
    print(f"  {len(docs)} documento(s) carregado(s)")

    print("Dividindo em chunks...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)
    print(f"  {len(chunks)} chunk(s) criado(s)")

    print("Gerando embeddings e armazenando no ChromaDB...")
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    db = Chroma.from_documents(
        chunks,
        embeddings,
        persist_directory=CHROMA_DIR,
        collection_name="chatbot-docs",
    )
    print(f"  Armazenados em {CHROMA_DIR}")
    print("Ingestao concluida!")

if __name__ == "__main__":
    ingest()

# Prepare the data: load, clean, split, and save in Chroma.

import os
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# Remove extra spaces and extra blank lines.
def clean_text(text):
    lines = []
    for line in text.split("\n"):
        lines.append(line.rstrip())  # remove spaces at the end of the line
    text = "\n".join(lines)
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")  # keep only one blank line
    return text.strip()


# Read every text file and cut it into small chunks.
def make_chunks():
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = []
    for filename in os.listdir("data"):
        with open("data/" + filename, encoding="utf-8") as f:
            text = clean_text(f.read())
        for piece in splitter.split_text(text):
            chunks.append(Document(page_content=piece, metadata={"source": filename}))
    return chunks


# The embedding model changes text into numbers. It runs on the CPU.
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
)

# Open the saved database (Chroma creates it if it does not exist).
store = Chroma(
    collection_name="python_notes",
    embedding_function=embeddings,
    persist_directory="chroma_db",
)

# Add the chunks only if the database is empty.
if len(store.get()["ids"]) == 0:
    store.add_documents(make_chunks())

print("Stored chunks:", len(store.get()["ids"]))

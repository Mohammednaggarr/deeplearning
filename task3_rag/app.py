import re
from pathlib import Path

import gradio as gr
import spaces
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

load_dotenv()  # on my PC: reads GEMINI_API_KEY from .env. On the Space: it comes from Secrets.

DATA_FOLDER = Path(__file__).parent / "data"
NOT_FOUND = "Sorry, this information is not in my data. / المعلومة دي مش موجودة في الداتا."


# ---------------- PART A: prepare the data (runs once at startup) ----------------

# 1) Clean
def clean_text(text):
    text = re.sub(r"<[^>]+>", " ", text)     # remove HTML tags like <p>
    text = re.sub(r"\[\d+\]", "", text)      # remove reference numbers like [1]
    text = re.sub(r"[ \t]+", " ", text)      # many spaces -> one space
    text = re.sub(r"\s*\n\s*", "\n", text)   # remove empty lines
    return text.strip()


# 2) Load: each file becomes one Document, and we remember its name as the source
def load_documents():
    documents = []
    for file in sorted(DATA_FOLDER.glob("*.txt")):
        text = clean_text(file.read_text(encoding="utf-8"))
        documents.append(Document(page_content=text, metadata={"source": file.name}))
    return documents


# 3) Split into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(load_documents())

# 4) Embeddings: text -> vector (this model understands Arabic and English)
embeddings = HuggingFaceEmbeddings(
    model_name="intfloat/multilingual-e5-small",
    model_kwargs={"device": "cpu"},
)

# 5) Store in Chroma, then make a retriever that returns the 6 closest chunks
vector_db = Chroma.from_documents(chunks, embeddings)
retriever = vector_db.as_retriever(search_kwargs={"k": 6})


# ---------------- PART B: the models ----------------

# The shape of the answer we want back from the model
class RagAnswer(BaseModel):
    found: bool = Field(description="True only if the answer is in the context")
    answer: str = Field(description="The answer, using only the context")
    sources: list[str] = Field(description="File names of the context parts that were used")


# max_retries=1: do not repeat a failed call, go to the fallback model directly
main_llm = ChatGoogleGenerativeAI(model="gemini-4-hydrogen", max_retries=1)
fallback_llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

# If the main model fails (error, rate limit...), LangChain tries the fallback model
structured_llm = main_llm.with_structured_output(RagAnswer, method="json_schema").with_fallbacks(
    [fallback_llm.with_structured_output(RagAnswer, method="json_schema")]
)


# ---------------- PART C: the prompts and chains ----------------

# Chain 1: use the memory to make a follow-up question clear
# "How tall is it?" -> "How tall is the Great Pyramid?"
rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system", "Rewrite the user's last question so it is clear without the chat history. "
               "Keep the same language. Do not answer it. Return only the question."),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])
rewrite_chain = rewrite_prompt | fallback_llm.with_fallbacks([main_llm]) | StrOutputParser()

# Chain 2: answer from the context only
answer_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are an assistant about ancient Egyptian landmarks.
Answer using ONLY the context below. Do not use your own knowledge.
If the answer is not in the context, set found to false.
Reply in the same language as the question.

Context:
{context}"""),
    ("human", "{question}"),
])
answer_chain = answer_prompt | structured_llm


# ---------------- PART D: the full RAG pipeline ----------------

# Memory: change the Gradio chat history into LangChain messages
def get_memory(history):
    messages = []
    for turn in history[-6:]:  # only the last 6 messages, to save tokens
        text = turn["content"]
        if isinstance(text, list):  # Gradio can send a list of parts, we want the text
            text = text[0]["text"]
        if turn["role"] == "user":
            messages.append(HumanMessage(text))
        else:
            messages.append(AIMessage(text))
    return messages


def ask(question, history):
    # 1) If there is an old conversation, make the question clear first
    memory = get_memory(history)
    if memory:
        question = rewrite_chain.invoke({"question": question, "history": memory})

    # 2) Retrieve the closest chunks
    docs = retriever.invoke(question)

    # 3) Put the chunks in one text, each with its file name
    context = "\n\n".join(f"[{doc.metadata['source']}]\n{doc.page_content}" for doc in docs)

    # 4) Get the structured answer
    return answer_chain.invoke({"context": context, "question": question})


# ---------------- PART E: the interface ----------------

def respond(message, history):
    result = ask(message, history)
    if not result.found:
        return NOT_FOUND
    return f"{result.answer}\n\n**Sources:** {', '.join(result.sources)}"


# Free Hugging Face Spaces run on "ZeroGPU", which expects one GPU function.
# We don't use the GPU (the models run on Google's servers), so this one does nothing.
@spaces.GPU
def zero_gpu_placeholder():
    pass


demo = gr.ChatInterface(
    fn=respond,
    title="Egypt Landmarks Assistant (RAG)",
    description="I answer only from my own data about ancient Egyptian landmarks.",
    examples=["Who built the Step Pyramid?", "Why was Abu Simbel moved?", "مين اللي اكتشف مقبرة توت عنخ آمون؟", "How much is a ticket to the pyramids?"],
    cache_examples=False,
)

if __name__ == "__main__":
    demo.launch()

# Python Knowledge Assistant (RAG)

import gradio as gr
import spaces
from pydantic import BaseModel, Field
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from ingest import store


# Required by Hugging Face ZeroGPU (our app does not use it)
@spaces.GPU
def gpu_check():
    return "ok"


# The shape of the answer
class RAGAnswer(BaseModel):
    answer: str = Field(description="Short answer based only on the sources")
    sources: list[str] = Field(description="Filenames used, or empty list if not found")


# Primary model and fallback model
llm = init_chat_model("groq:openai/gpt-oss-120b", temperature=0)
backup_llm = init_chat_model("groq:openai/gpt-oss-20b", temperature=0)
llm_safe = llm.with_fallbacks([backup_llm])
structured_llm = llm.with_structured_output(RAGAnswer, method="json_schema").with_fallbacks([
    backup_llm.with_structured_output(RAGAnswer, method="json_schema")
])

# Prompt 1: answer from the sources only
RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a Python knowledge assistant. "
     "Answer the user's question using only the provided context. "
     "Do not use outside knowledge. "
     "If the answer is not available in the context, respond with: "
     "'The answer is not available in the provided data.' "
     "Never invent information or sources.\n\n"
     "Context:\n{context}"),
    ("human", "{question}"),
])
rag_chain = RAG_PROMPT | structured_llm

# Prompt 2: turn a follow-up question into a full question
REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "If the last message depends on the chat history, rewrite it into one complete question. "
     "If it is already clear, return it unchanged. Return only the question."),
    ("human", "History:\n{history}\n\nLast message: {question}"),
])
rewriter = REWRITE_PROMPT | llm_safe | StrOutputParser()


# Find the 3 best chunks, then ask the model
def ask_rag(question):
    docs = store.similarity_search(question, k=3)

    context = ""
    files = []
    for d in docs:
        context += "Source: " + d.metadata["source"] + "\n" + d.page_content + "\n\n"
        files.append(d.metadata["source"])

    res = rag_chain.invoke({"context": context, "question": question})

    # Keep only filenames that were really found by the search
    sources = []
    for s in res.sources:
        if s in files and s not in sources:
            sources.append(s)
    return {"answer": res.answer, "sources": sources}


# Gradio can send an old message as plain text or as a list. Get the text.
def get_text(content):
    if isinstance(content, str):
        return content
    return content[0]["text"]


# Gradio calls this function for every message
def respond(message, history):
    search_q = message
    if history:
        text = ""
        for item in history[-4:]:  # the last 4 messages
            text += item["role"] + ": " + get_text(item["content"]) + "\n"
        search_q = rewriter.invoke({"history": text, "question": message})

    res = ask_rag(search_q)
    if res["sources"]:
        return res["answer"] + "\n\nSources: " + ", ".join(res["sources"])
    return res["answer"]


demo = gr.ChatInterface(
    respond,
    title="Python Knowledge Assistant (RAG)",
    description="I answer Python questions from my text files only. "
    "Use the trash icon to clear the chat.",
    examples=["What is a Python list?", "What is a Python dictionary?", "Who invented the telephone?"],
    cache_examples=False,
)

if __name__ == "__main__":
    demo.launch()

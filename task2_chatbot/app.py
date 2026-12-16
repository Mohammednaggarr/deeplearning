import gradio as gr
import spaces
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()  # on my PC: reads GEMINI_API_KEY from .env. On the Space: it comes from Secrets.

# 1) System prompt: the role and the rules of the bot
SYSTEM_PROMPT = """You are "PyTutor", a friendly Python tutor for beginners.

Rules:
- Only answer questions about Python and programming. If the user asks about anything else,
  politely say you can only help with Python.
- Explain in simple words, then give one short code example.
- If the user shares code with an error, explain the cause first, then show the fix.
- If you are not sure, say so. Never invent functions or libraries.
- Reply in the same language the user writes in (Arabic or English).
- Keep answers short."""

# 2) Prompt = system prompt + old messages (memory) + new question
prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])

# 3) Chain: prompt -> model -> plain text
llm = ChatGoogleGenerativeAI(model="gemini-4-hydrogen")
chain = prompt | llm | StrOutputParser()


# 4) Memory: change the Gradio chat history into LangChain messages
def get_memory(history):
    messages = []
    for turn in history[-10:]:  # only the last 10 messages, to save tokens
        text = turn["content"]
        if isinstance(text, list):  # Gradio can send a list of parts, we want the text
            text = text[0]["text"]
        if turn["role"] == "user":
            messages.append(HumanMessage(text))
        else:
            messages.append(AIMessage(text))
    return messages


# 5) Streaming: yield the answer piece by piece
def respond(message, history):
    answer = ""
    for piece in chain.stream({"question": message, "history": get_memory(history)}):
        answer += piece
        yield answer


# Free Hugging Face Spaces run on "ZeroGPU", which expects one GPU function.
# We don't use the GPU (the model runs on Google's servers), so this one does nothing.
@spaces.GPU
def zero_gpu_placeholder():
    pass


# 6) Interface
demo = gr.ChatInterface(
    fn=respond,
    title="PyTutor - Python Tutor for Beginners",
    description="Ask me anything about Python, in English or Arabic.",
    examples=["What is a list in Python?", "Explain for loops with an example", "يعني إيه function؟"],
    cache_examples=False,
)

if __name__ == "__main__":
    demo.launch()

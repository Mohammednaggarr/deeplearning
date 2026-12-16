# Task 2: Python Learning Assistant
# A simple chatbot with a system prompt, memory, and streaming.

import gradio as gr
import spaces
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage


# Required by Hugging Face ZeroGPU. Our app does not use the GPU,
# because the model runs on Groq.
@spaces.GPU
def gpu_check():
    return "ok"


# Step 1: Connect the model.
# ChatGroq reads the API key from the GROQ_API_KEY environment variable.
model = ChatGroq(model="openai/gpt-oss-20b", temperature=0.3)

# Step 2: The system prompt tells the model how to behave.
SYSTEM_PROMPT = """You are a friendly Python tutor.
Help beginners understand Python programming using simple explanations
and short code examples. Explain concepts step by step and avoid
complicated technical language."""


# Gradio can send an old message as plain text or as a list. Get the text.
def get_text(content):
    if isinstance(content, str):
        return content
    return content[0]["text"]


# Step 3: Build the conversation memory as a simple list of messages.
def build_messages(question, history):
    messages = [SystemMessage(SYSTEM_PROMPT)]

    # Gradio gives us the old messages of this user session only.
    for old in history:
        text = get_text(old["content"])
        if old["role"] == "user":
            messages.append(HumanMessage(text))
        else:
            messages.append(AIMessage(text))

    # The new question goes at the end of the list.
    messages.append(HumanMessage(question))
    return messages


# Step 4: Stream the answer piece by piece.
def chat(question, history):
    messages = build_messages(question, history)
    answer = ""

    try:
        for chunk in model.stream(messages):
            answer = answer + chunk.text
            yield answer  # show the text that we have so far
    except Exception as error:
        print("Error:", error)
        yield "Sorry, the model is not available now. Please try again."


# Step 5: Create the chat page with the default Gradio design.
demo = gr.ChatInterface(
    fn=chat,
    title="Python Learning Assistant",
    description="Ask me simple questions about Python. "
    "Use the trash icon to clear the conversation.",
    examples=[
        "What is a variable in Python?",
        "How do I write a for loop?",
        "What is the difference between a list and a tuple?",
    ],
    cache_examples=False,
)

if __name__ == "__main__":
    demo.launch()

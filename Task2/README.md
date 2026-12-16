---
title: Python Learning Assistant
emoji: 🐍
colorFrom: blue
colorTo: yellow
sdk: gradio
sdk_version: 6.33.1
python_version: "3.12.12"
app_file: app.py
pinned: false
---

# Task 2: Python Learning Assistant

> The block at the top of this file (between the `---` lines) is the settings for Hugging Face Spaces. Do not delete it.

## 1. Main idea

This is a chatbot that teaches Python to beginners. It has:

- a **system prompt** that tells the model to act like a friendly tutor
- **memory**, so it understands follow-up questions
- **streaming**, so the answer appears piece by piece
- a simple **Gradio** chat page

```
User message + old messages + system prompt -> LLM -> streamed answer
```

## 2. Installation

You need Python 3.11 or newer. Open a terminal in the `Task2` folder and run:

```
pip install -r requirements.txt
```

Create a free API key at https://console.groq.com/keys and save it as an environment variable.

Windows PowerShell:

```
$env:GROQ_API_KEY = "your-key-here"
```

Mac or Linux:

```
export GROQ_API_KEY="your-key-here"
```

Never write the key inside `app.py`.

## 3. How to run

```
python app.py
```

Open http://127.0.0.1:7860 in your browser. Press `Ctrl + C` in the terminal to stop.

## 4. Code explanation

**Step 1 - The model.** `ChatGroq(...)` connects to the Groq API. It finds the API key in the `GROQ_API_KEY` environment variable. `temperature=0.3` means the answers are mostly stable, with a little variety.

**Step 2 - The system prompt.** This is a hidden instruction. The user does not see it, but the model reads it before every answer.

**Step 3 - The memory.** A language model does not remember anything by itself. We must send the old messages again every time. The function `build_messages()` creates a list in this order:

1. `SystemMessage`: the instruction
2. `HumanMessage` and `AIMessage`: the old questions and answers
3. `HumanMessage`: the new question

Gradio gives our function a list called `history`. Every browser session has its own `history`, so users cannot see each other's messages. The trash icon makes `history` empty, so the chatbot forgets the conversation.

In this Gradio version, one old message looks like this:

```python
{"role": "user", "content": [{"type": "text", "text": "What is a list?"}]}
```

On the web page, `content` is a list like this. When another program calls the app, `content` is plain text. The small function `get_text()` works with both.

**Step 4 - Streaming.** `model.stream()` gives small pieces of the answer. Each piece is called a chunk. We add every chunk to `answer` and show it immediately.

**What does `yield` do?** `return` gives one result and ends the function. `yield` gives a result, pauses the function, and then continues from the same place. A function that uses `yield` is called a **generator**.

```python
def count():
    yield 1
    yield 2
    yield 3

for number in count():
    print(number)   # prints 1, then 2, then 3
```

In the chatbot, every `yield answer` updates the message on the screen. This is why the text seems to be typed live.

**The try-except block.** If the API has a problem, the user sees a polite message. The real error is printed in the terminal.

**Step 5 - The interface.** `gr.ChatInterface` creates the message box, the chat history, the example buttons, and the trash icon. We only give it our `chat` function and some text.

## 5. Example conversation and test results

This is a shortened version of a real test on 16 December 2026. The exact words will be different each time.

```
User:      What is a variable in Python?
Assistant: Think of a variable as a label you give to a piece of information
           so you can use it later. Example: x = 5

User:      Can you give me another example of it?
Assistant: Sure! Let's build a tiny "budget tracker" that uses a few variables.
           income = 1200 ...

User:      What was my first question?
Assistant: Your first question was: "What is a variable in Python?"
```

| Test | Result |
|---|---|
| Streaming | The first answer arrived in hundreds of small updates, starting after about 0.8 seconds |
| Memory | The chatbot understood "it" and remembered the first question |
| Empty history (same as clicking the trash icon) | The chatbot no longer knew the old questions |

## 6. Deploy on Hugging Face Spaces

**Status: deployed on 16 December 2026.** Live app: https://huggingface.co/spaces/MohammedNaggar/chatBotTask

The answers, the memory, and the clear button were tested on the live page and work correctly. These are the steps:

**Important:** In December 2026, the Hugging Face documentation says that a normal CPU Gradio Space needs a paid plan (PRO). A free account can still host up to 2 Gradio Spaces on **ZeroGPU** hardware, if the email is verified and the account is older than 30 days. Check the current rules here: https://huggingface.co/docs/hub/spaces-overview

1. **Create an account.** Go to https://huggingface.co/join, fill in the form, and verify your email.
2. **Create a Space.** Go to https://huggingface.co/new-space and write a name, for example `python-learning-assistant`.
3. **Select the Gradio SDK.** Choose **Gradio** and a blank template. For hardware, choose **ZeroGPU** with a free account, or **CPU Basic** with a PRO account. Then create the Space.
4. **Upload the files.** Open the **Files** tab, choose to add or upload files, and upload `app.py`, `requirements.txt`, and `README.md`. Then commit the changes.
5. **Add the API key as a secret.** Open the **Settings** tab and find the section for variables and secrets. Add a new **secret** (not a variable, because variables are public). The name must be `GROQ_API_KEY` and the value is your key.
6. **Run and test.** The Space builds by itself after every upload. Wait until the status is **Running**, open the **App** tab, and test:
   - Click an example question. The answer must appear gradually.
   - Ask a follow-up question. The chatbot must remember the topic.
   - Click the trash icon. The chatbot must forget the conversation.
   - If something fails, open **Logs** and read the last lines.

**What is `gpu_check` in `app.py`?** ZeroGPU Spaces need at least one function with `@spaces.GPU`. Without it, the Space can stop with the error `No @spaces.GPU function detected during startup`. Our app never calls this function, because the model runs on Groq and not on the Space.

## 7. Common problems

| Problem | Solution |
|---|---|
| The app stops and says the API key is missing | Set `GROQ_API_KEY` in the same terminal, then run again |
| "Sorry, the model is not available now" | Read the error in the terminal. Usually the key is wrong or the free limit is finished |
| The model was removed by Groq | Choose another model from https://console.groq.com/docs/models |

## 8. Instructor discussion questions

**1. What is a system prompt?**
It is a hidden instruction that tells the model how to behave. Here it tells the model to be a friendly Python tutor.

**2. How does the chatbot remember old messages?**
The model has no memory. We send the full list of old messages with every new question.

**3. How do you keep users separate?**
Gradio gives every browser session its own `history` list. We do not save messages in a global variable, so they never mix.

**4. What is the difference between `return` and `yield`?**
`return` gives one result and ends the function. `yield` gives a result, pauses, and continues later. This lets us show the answer while it is being created.

**5. Why do you use an environment variable for the API key?**
The key is like a password. If it is inside the code, anyone who sees the code can use it.

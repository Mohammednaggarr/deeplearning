---
title: Python Knowledge Assistant
emoji: 📚
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.33.1
python_version: "3.12.12"
app_file: app.py
pinned: false
---

# Task 3: RAG - Python Knowledge Assistant

> The block at the top of this file is the settings for Hugging Face Spaces. Do not delete it.

## 1. Main idea

RAG means **Retrieval-Augmented Generation**. We search our own files first, then the model answers from what we found. It is like an open-book exam.

```
Question -> Search -> Relevant chunks -> Prompt -> LLM -> Answer + Sources
```

| File | What it does |
|---|---|
| `rag.ipynb` | The full project explained step by step, with real results |
| `ingest.py` | Loads, cleans, and splits the files, then saves them in Chroma |
| `app.py` | The RAG chain, the memory, and the Gradio chat page |
| `data/` | Three text files about Python |
| `chroma_db/` | The saved database |

## 2. Installation

You need Python 3.11 or newer. Open a terminal in the `Task3` folder:

```
pip install -r requirements.txt
```

Create a free key at https://console.groq.com/keys and save it as an environment variable. In Windows PowerShell:

```
$env:GROQ_API_KEY = "your-key-here"
```

On Mac or Linux:

```
export GROQ_API_KEY="your-key-here"
```

## 3. How to run

```
python app.py
```

Open http://127.0.0.1:7860 in your browser. The first run downloads the embedding model (about 90 MB).

If you change the text files, delete the `chroma_db` folder and run `python ingest.py`.

## 4. The steps

| Step | What we do | Main code |
|---|---|---|
| 1. Models | Primary model + fallback model | `init_chat_model`, `with_fallbacks` |
| 2. Load | Read each file and save its filename | `Document` |
| 3. Clean and split | Remove extra spaces, cut into chunks of up to 500 characters | `clean_text`, `RecursiveCharacterTextSplitter` |
| 4. Embeddings | Change text into numbers that represent its meaning | `HuggingFaceEmbeddings` |
| 5. Vector store | Save the chunks and find the 3 closest ones | `Chroma`, `similarity_search` |
| 6. RAG chain | Send the chunks and the question to the model | `RAG_PROMPT \| structured_llm` |
| 7. Memory | Turn "How do I create one?" into a full question | `rewriter` |
| 8. App | Show the chat page | `gr.ChatInterface` |

**Chunk overlap** means up to 50 characters can be repeated in the next chunk, so an idea is not cut in the middle.

**Fallback:** if the first model gives an error, `with_fallbacks` sends the same prompt and the same chunks to the second model.

**Structured output:** `RAGAnswer` says that the model must return an `answer` (text) and `sources` (a list). `ask_rag()` removes any filename that the search did not find, then returns a dictionary:

```python
{"answer": "A Python list is an ordered collection of items.", "sources": ["data_structures.txt"]}
```

**Memory:** every browser session has its own `history`. The history is used only to understand the question. Then we search our files again, so the answer still comes from the files.

**`gpu_check`:** free Hugging Face accounts use ZeroGPU Spaces, which need one function with `@spaces.GPU`. Our app does not use the GPU, because the model runs on Groq. The small embedding model runs on the CPU (`device: cpu`).

## 5. Test results

These are real results from the Groq models on 16 December 2026. All the outputs are saved in `rag.ipynb`.

| # | Question | Result | Sources |
|---|---|---|---|
| 1 | What is a Python variable? | Correct answer | python_basics.txt |
| 2 | What is a Python list? | Correct answer | data_structures.txt |
| 3 | How do I create one? (after question 2) | Understood as "How do I create a Python list?" and answered correctly | data_structures.txt |
| 4 | What is a Python dictionary? | Correct answer | data_structures.txt |
| 5 | Who invented the telephone? | Refused: not available | None |
| 6 | What is the capital of France? | Refused: not available | None |
| 7 | Broken primary model + "What is a Python tuple?" | The fallback model answered correctly | data_structures.txt |

Without our files, the same model answered question 5 from its own memory ("Alexander Graham Bell..."). With RAG it refused. This shows that the rules work.

## 6. Deploy on Hugging Face Spaces

**Status: deployed on 16 December 2026.** Live app: https://huggingface.co/spaces/MohammedNaggar/RagAssistanatTask

Tested on the live page: "What is a Python list?", the follow-up "How do I create one?", and "What is the capital of France?" (refused). All three worked correctly. These are the steps:

1. Create a new Space at https://huggingface.co/new-space and choose the **Gradio** SDK. With a free account, choose **ZeroGPU** hardware.
2. Upload `app.py`, `ingest.py`, `requirements.txt`, `README.md`, and the `data` folder. The app creates the database by itself.
3. In **Settings**, add a new **secret** with the name `GROQ_API_KEY` and your key as the value.
4. Wait until the status is **Running**, then test the questions above.

## 7. Instructor discussion questions

**1. What is RAG, and why do we use it?**
RAG searches our own data first, then the model answers from that data. It reduces invented answers and lets us show the sources.

**2. What is an embedding?**
A list of numbers that represents the meaning of a text. We compare the numbers to find the closest chunks.

**3. Why do we split the text into chunks?**
Small chunks make the search more exact, and we send only the useful parts to the model.

**4. What happens if the primary model fails?**
`with_fallbacks` sends the same prompt and the same chunks to the second model, so the user still gets an answer.

**5. Why do we rewrite the follow-up question?**
"How do I create one?" does not say what "one" is, so the search cannot find the right chunk. The rewriter uses the history to make a full question.

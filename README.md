# LLM Final Practical Exam

| Task | Description | Folder |
|---|---|---|
| 1 | Compares 3 Gemini models on the same questions: quality, speed and tokens | `task1_model_comparison` |
| 2 | PyTutor: a LangChain chatbot with a system prompt, memory and streaming | `task2_chatbot` |
| 3 | RAG assistant about ancient Egyptian landmarks: answers only from its own data | `task3_rag` |

## RAG pipeline (Task 3)

Load text files -> clean -> split into chunks -> embeddings -> Chroma -> retrieve the closest chunks -> Gemini (with a fallback model) -> structured answer with sources

## How to run

Use Python 3.12.

1. Get a free API key from https://aistudio.google.com/apikey
2. Copy `.env.example` to `.env` and put the key inside it.
3. Install the libraries and run:

```
pip install gradio==6.33.1 -r task2_chatbot/requirements.txt
python task2_chatbot/app.py

pip install gradio==6.33.1 -r task3_rag/requirements.txt
python task3_rag/app.py
```

For Task 1, also run `pip install notebook pandas`, then open the notebook and run all cells.

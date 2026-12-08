# Interview RAG Chatbot

A Streamlit app for asking questions about interview documents. It uses Groq to answer and Ollama embeddings with ChromaDB for local document search.

## Setup

1. Install Python dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Install and start [Ollama](https://ollama.com/), then download the embedding model:

   ```bash
   ollama pull nomic-embed-text
   ```

3. Create a `.env` file in the project directory with your Groq API key:

   ```env
   GROQ_API_KEY=your_api_key
   ```

   Optionally, set `GROQ_MODEL` to another model ID enabled for your Groq account. The default is `llama-3.3-70b-versatile`.

4. Put documents in `interview_docs/`. Supported formats: TXT, PDF, DOCX, CSV, XLSX, and Markdown.

## Run

```bash
streamlit run app.py
```

Use **Re-index Database** in the sidebar after changing the documents to rebuild the search index. The app builds each re-index into a new versioned directory and switches to it after a successful build, so it does not try to delete Chroma files that may still be locked. Previous database directories are retained and can be removed after stopping the app if disk space needs to be reclaimed. The sidebar reports whether the current source files match the indexed file manifest. Older indexes without a manifest are marked **Needs re-index**.

## Timing logs

The app writes rotating logs to `rag_timings.log` in the project directory. They include index-build and initialization durations, plus separate retrieval and model generation times for each question. Query logs include a request ID, chunk count, and context size; they do not include the question or answer text. This helps identify whether local search or model generation is taking most of the time.

# Local RAG Layer

Two-script local RAG pipeline:

- **`ingest.py` (script A)** — deterministic: parses `.txt`/`.md` files from `docs/`,
  chunks them, embeds each chunk with a local sentence-transformers model
  (`all-MiniLM-L6-v2`), and stores the vectors in a local ChromaDB database
  (`chroma_db/`). No data leaves your machine.
- **`query.py` (script B)** — interactive chat: embeds your question with the same
  local model, retrieves the top-k most similar chunks from ChromaDB, and asks
  the Anthropic API to answer using only that context (bearer-token auth).

## Setup

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Usage

1. Drop your `.txt` / `.md` files into `docs/` (subfolders are fine).
2. Build / update the index (idempotent — unchanged files are skipped,
   changed files re-embedded, deleted files purged):

   ```powershell
   .venv\Scripts\python.exe ingest.py
   # full rebuild:
   .venv\Scripts\python.exe ingest.py --rebuild
   ```

3. Chat over your corpus:

   ```powershell
   .venv\Scripts\python.exe query.py --token <YOUR_ANTHROPIC_BEARER_TOKEN>
   ```

   Options: `--model` (default `claude-opus-4-8`), `--top-k` (default 5).
   In-chat commands: `/viz` regenerates and opens the embeddings map,
   `/reset` clears history, `/exit` quits.

   Before each API call, the full enriched prompt (retrieved context +
   question) is displayed for approval (`y` to send, anything else discards).
   Every approved prompt is appended to `prompt_log.json` (timestamp, model,
   question, retrieved sources with distances, system prompt, enriched prompt)
   before it is sent.

4. (Optional) Explore what's inside the vector DB:

   ```powershell
   .venv\Scripts\python.exe visualize.py
   ```

   Generates `embeddings_map.html` (self-contained, works offline) and opens
   it in your browser: a 2D PCA map of every chunk, colored by source file.
   Hover for snippets, click a point for the full chunk text and its nearest
   neighbours by cosine similarity, search to highlight matches, toggle files
   in the legend, zoom/pan, or switch to a sortable table view. Also available
   from inside the chat via the `/viz` command.

   The map follows your OS light/dark preference:

   **Light mode**

   ![Embeddings map, light mode](assets/embeddings-map-light.png)

   **Dark mode**

   ![Embeddings map, dark mode](assets/embeddings-map-dark.png)

## How it works

- Chunking is a pure function of file content (paragraph packing, ~1500 chars
  per chunk with 200-char overlap), and chunk IDs are content hashes — so
  re-running ingest on the same corpus is a no-op.
- Ingest and query share `common.py`, guaranteeing the same embedding model and
  the same normalization on both sides (cosine similarity space).
- Retrieved chunks are injected into each user turn inside `<documents>` tags;
  the system prompt instructs the model to answer only from those documents and
  cite source filenames.

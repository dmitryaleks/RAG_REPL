"""Script B — interactive RAG chat.

Embeds each question with the same local model used at ingest time, retrieves
the top-k most similar chunks from ChromaDB, and asks the Anthropic API to
answer using only that retrieved context. Authenticates with a bearer token
passed on the command line.

Usage:
    python query.py --token <BEARER_TOKEN> [--model claude-opus-4-8] [--top-k 5]
"""

import argparse
import json
import sys
from datetime import datetime, timezone

import anthropic

from common import PROJECT_ROOT, get_collection, get_embedder

# Document text can contain characters outside the Windows console codepage;
# utf-8-sig on stdin also swallows a BOM when input is piped in.
sys.stdin.reconfigure(encoding="utf-8-sig", errors="replace")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

PROMPT_LOG = PROJECT_ROOT / "prompt_log.json"

SYSTEM_PROMPT = """You are a helpful assistant that answers questions using ONLY the reference documents provided inside <documents> tags in the conversation.

Rules:
- Base every factual claim on the provided documents; do not use outside knowledge.
- Cite the source filename(s) you used, e.g. (source: notes.md).
- If the documents do not contain the answer, say so plainly instead of guessing.
- Keep answers concise and directly address the question."""


def retrieve(collection, embedder, question: str, top_k: int):
    query_embedding = embedder.encode([question], normalize_embeddings=True).tolist()
    return collection.query(
        query_embeddings=query_embedding,
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )


def build_user_message(question: str, results) -> str:
    parts = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        parts.append(
            f'<document source="{meta["source"]}" chunk="{meta["chunk_index"]}">\n{doc}\n</document>'
        )
    documents = "\n".join(parts)
    return f"<documents>\n{documents}\n</documents>\n\n{question}"


def approve_prompt(enriched_prompt: str) -> bool:
    """Show the enriched prompt and ask the user to confirm before sending."""
    print("\n--- enriched prompt (will be sent to Anthropic) " + "-" * 20)
    print(enriched_prompt)
    print("-" * 68)
    try:
        answer = input("Send this prompt? [y/N]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    return answer in ("y", "yes")


def log_prompt(model: str, question: str, results, enriched_prompt: str, history_turns: int) -> None:
    """Append the outgoing enriched prompt to prompt_log.json (a JSON array)."""
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "question": question,
        "sources": [
            {
                "source": meta["source"],
                "chunk_index": meta["chunk_index"],
                "distance": round(dist, 4),
            }
            for meta, dist in zip(results["metadatas"][0], results["distances"][0])
        ],
        "system_prompt": SYSTEM_PROMPT,
        "enriched_prompt": enriched_prompt,
        "prior_history_turns": history_turns,
    }
    entries = []
    if PROMPT_LOG.exists():
        try:
            entries = json.loads(PROMPT_LOG.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            print(f"warning: {PROMPT_LOG.name} was unreadable — starting a fresh log.")
    entries.append(record)
    PROMPT_LOG.write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")


def print_sources(results) -> None:
    print("  [retrieved context]")
    for meta, dist in zip(results["metadatas"][0], results["distances"][0]):
        print(f"    - {meta['source']} (chunk {meta['chunk_index']}, distance {dist:.3f})")


def chat_loop(client, collection, embedder, model: str, top_k: int) -> None:
    history: list[dict] = []
    print(
        "RAG chat ready. Ask a question, or use /viz to regenerate the embeddings map, "
        "/reset to clear history, /exit to quit."
    )

    while True:
        try:
            question = input("\nYou: ").strip().lstrip("\ufeff").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not question:
            continue
        if question.lower() in ("/exit", "/quit"):
            return
        if question.lower() == "/reset":
            history.clear()
            print("History cleared.")
            continue
        if question.lower() == "/viz":
            try:
                from visualize import generate

                print(generate())
            except Exception as exc:
                print(f"error: could not generate the embeddings map: {exc}")
            continue

        results = retrieve(collection, embedder, question, top_k)
        print_sources(results)

        enriched_prompt = build_user_message(question, results)
        if not approve_prompt(enriched_prompt):
            print("Discarded — nothing was sent.")
            continue
        log_prompt(model, question, results, enriched_prompt, history_turns=len(history))

        history.append({"role": "user", "content": enriched_prompt})
        print("\nAssistant: ", end="", flush=True)
        try:
            with client.messages.stream(
                model=model,
                max_tokens=4096,
                thinking={"type": "adaptive"},
                system=SYSTEM_PROMPT,
                messages=history,
            ) as stream:
                for text in stream.text_stream:
                    print(text, end="", flush=True)
                final = stream.get_final_message()
        except anthropic.AuthenticationError:
            history.pop()
            print("\nerror: authentication failed — check the bearer token passed via --token.")
            continue
        except anthropic.RateLimitError:
            history.pop()
            print("\nerror: rate limited — wait a moment and ask again.")
            continue
        except anthropic.APIConnectionError:
            history.pop()
            print("\nerror: could not reach the Anthropic API — check your network.")
            continue
        except anthropic.APIStatusError as exc:
            history.pop()
            print(f"\nerror: API returned {exc.status_code}: {exc.message}")
            continue

        answer = "".join(block.text for block in final.content if block.type == "text")
        history.append({"role": "assistant", "content": answer})
        print()


def main() -> int:
    parser = argparse.ArgumentParser(description="Interactive RAG chat over the local vector DB.")
    parser.add_argument(
        "--token",
        required=True,
        help="Anthropic credential: an API key (sk-ant-api...) or an OAuth bearer token",
    )
    parser.add_argument("--model", default="claude-opus-4-8", help="Claude model ID")
    parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve per question")
    args = parser.parse_args()

    try:
        collection = get_collection(create=False)
    except Exception:
        print("error: vector DB not found — run `python ingest.py` first.", file=sys.stderr)
        return 1
    if collection.count() == 0:
        print("error: vector DB is empty — add files to docs/ and run `python ingest.py`.", file=sys.stderr)
        return 1

    print("Loading embedding model...")
    embedder = get_embedder()

    # API keys (sk-ant-api...) travel in the x-api-key header; anything else
    # is treated as an OAuth token and sent as Authorization: Bearer.
    if args.token.startswith("sk-ant-api"):
        client = anthropic.Anthropic(api_key=args.token)
    else:
        client = anthropic.Anthropic(auth_token=args.token)
    chat_loop(client, collection, embedder, args.model, args.top_k)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""
RAG Web App — Flask Backend
Local:  python app.py  →  visit http://localhost:5000
Render: auto-started via gunicorn (see Procfile)
"""

import os
import sys
import json
from flask import Flask, render_template, request, jsonify

try:
    from groq import Groq
except ImportError:
    sys.exit("❌  Run: pip install groq")

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    sys.exit("❌  Run: pip install sentence-transformers")

try:
    import numpy as np
except ImportError:
    sys.exit("❌  Run: pip install numpy")

# ═══════════════════════════════════════════════════════════════
#  CONFIG
# ═══════════════════════════════════════════════════════════════
EMBED_MODEL   = "all-MiniLM-L6-v2"
CHAT_MODEL    = "llama-3.3-70b-versatile"
CHUNK_SIZE    = 400
CHUNK_OVERLAP = 60
TOP_K         = 3

# ═══════════════════════════════════════════════════════════════
#  KNOWLEDGE BASE
# ═══════════════════════════════════════════════════════════════
SAMPLE_DOCS = [
    {
        "title": "Introduction to Large Language Models",
        "content": """
Large Language Models (LLMs) are neural networks trained on massive text corpora
using self-supervised learning. They are based on the Transformer architecture,
introduced by Vaswani et al. in 2017, which uses self-attention mechanisms to
model long-range dependencies in text.

Training LLMs involves two main phases: pre-training on a large unlabelled corpus
by predicting the next token, and fine-tuning on task-specific data with human
feedback — a process called Reinforcement Learning from Human Feedback (RLHF).
Models like GPT-4, Claude, and Gemini are trained using variants of this pipeline.

The key capabilities of LLMs include text generation, summarisation, translation,
question answering, and code generation. Their performance is strongly correlated
with model size, dataset size, and compute — a relationship known as Scaling Laws.

LLMs have a context window — the maximum number of tokens they can process in
one call. Despite advances, LLMs still suffer from hallucination: generating
plausible-sounding but factually incorrect text. Retrieval-Augmented Generation
is the primary technique used to reduce hallucination in production systems.
        """,
    },
    {
        "title": "Retrieval-Augmented Generation (RAG)",
        "content": """
Retrieval-Augmented Generation (RAG) combines a retrieval system with a generative
model to produce grounded, factual responses. It was introduced by Lewis et al.
(2020) at Facebook AI Research.

The RAG pipeline has four steps:
1. CHUNKING: Source documents are split into smaller pieces, typically 256 to 512
   tokens, with a small overlap to preserve context across chunk boundaries.
2. EMBEDDING: Each chunk is encoded into a dense vector using an embedding model
   such as Sentence Transformers or OpenAI text-embedding-3-small.
3. RETRIEVAL: At query time, the question is embedded and the top-k most similar
   chunks are retrieved using cosine similarity search.
4. GENERATION: Retrieved chunks are injected into the LLM prompt as context.
   The LLM is instructed to answer using only the provided context, which
   significantly reduces hallucination.

Key trade-offs in RAG design:
- Chunk size: smaller chunks give higher retrieval precision; larger chunks
  provide more context per result.
- Top-k: retrieving too few chunks risks missing relevant information;
  too many chunks add noise. k=3 to k=5 is a practical default.
- Embedding model: higher-dimensional embeddings are more expressive but slower.
- Re-ranking: a cross-encoder re-ranker can improve precision significantly.

RAG is preferred over fine-tuning when knowledge needs to be updated frequently,
when transparency and citations are required, or when compute budget is limited.
        """,
    },
    {
        "title": "Evaluating RAG Systems",
        "content": """
Evaluating RAG systems requires measuring quality along three key axes:

1. FAITHFULNESS: Does the generated answer stay within the bounds of the
   retrieved context? Measured by decomposing the answer into atomic claims
   and checking each claim against the context.
   Score = verified claims divided by total claims.

2. ANSWER RELEVANCY: Does the answer actually address the user question?
   Measured by generating synthetic questions from the answer and computing
   their semantic similarity to the original question.

3. CONTEXT RECALL: Were the right chunks retrieved? Measured by checking
   whether the ground-truth answer can be attributed to the retrieved chunks.
   Score = attributed sentences divided by total sentences in ground truth.

These three metrics form the core of the RAGAS evaluation framework,
introduced by Es et al. in 2023, the standard open-source library
for automated RAG evaluation.

Best practices:
- Manually curate 20 to 50 golden question-answer pairs from your documents.
- Use an LLM as judge to score each metric on a 0 to 1 scale.
- Always manually review at least 5 LLM judge decisions to calibrate trust.
- Track metrics over time; a regression in faithfulness is a red flag.

Practical targets: Faithfulness above 0.85, Relevancy above 0.80,
Context Recall above 0.75.
        """,
    },
    {
        "title": "Prompt Engineering Techniques",
        "content": """
Prompt engineering is the practice of crafting inputs to LLMs to reliably
elicit desired outputs. It is the fastest and cheapest way to improve model
behaviour without any fine-tuning.

Core techniques:

ZERO-SHOT PROMPTING: Ask the model directly without any examples. Works well
for simple tasks where the model has strong prior knowledge.

FEW-SHOT PROMPTING: Provide 2 to 5 input-output examples before the actual
query. Dramatically improves performance on structured output tasks like JSON
extraction or text classification.

CHAIN-OF-THOUGHT (COT): Instruct the model to think step by step before giving
an answer. Significantly improves reasoning on maths and logic tasks.
Works best in models with more than 100 billion parameters.

SYSTEM PROMPTS: In chat models, the system prompt sets a persistent persona
and ruleset. Keep system prompts concise to preserve model attention.

PROMPT INJECTION DEFENCE: In production RAG systems, always separate user input
from injected context using clearly labelled XML or markdown delimiters.

Common failure modes:
- Verbosity bias: LLM judges prefer longer answers even when shorter is better.
- Sycophancy: models agree with the user even when the user is wrong.
- Prompt drift: a prompt that worked on one model may break after an upgrade.
        """,
    },
    {
        "title": "LLM Agents and Tool Use",
        "content": """
LLM agents extend language models beyond text generation by giving them access
to external tools such as APIs, databases, code interpreters, and web search,
allowing them to plan and execute multi-step actions.

The ReAct pattern, introduced by Yao et al. in 2022, interleaves Reasoning
and Acting in a loop: Thought, Action, Observation, repeating until the agent
reaches a final answer. This loop is managed entirely by the LLM itself.

Tool use in modern APIs works in four stages:
1. Available tools are defined as JSON schemas describing their inputs.
2. The LLM decides which tool to call and with what arguments.
3. The calling code executes the tool and returns the result.
4. The LLM incorporates the result and either calls another tool or answers.

Key design decisions:
- MAX STEPS: always cap the agent loop to prevent infinite loops.
- HUMAN IN THE LOOP: for high-stakes actions, add a confirmation step.
- STRUCTURED OUTPUT: force tool arguments to a JSON schema.
- OBSERVABILITY: log every thought, tool call, and observation.

Common failure modes:
- Hallucinated tool calls: the model invents tool names that do not exist.
- Looping: the agent repeats the same tool call indefinitely.
- Context overflow: long agent trajectories exceed the context window.
        """,
    },
]

EVAL_QUESTIONS = [
    {
        "question": "What are the four steps in a RAG pipeline?",
        "ground_truth": "The four steps are: 1) Chunking documents into smaller pieces, 2) Embedding chunks into dense vectors, 3) Retrieving top-k similar chunks via cosine similarity, 4) Generation where retrieved chunks are injected into the LLM prompt.",
    },
    {
        "question": "What is faithfulness in RAG evaluation and how is it measured?",
        "ground_truth": "Faithfulness measures whether the generated answer stays within the bounds of the retrieved context. It is measured by decomposing the answer into atomic claims and checking each against the context.",
    },
    {
        "question": "What is Chain-of-Thought prompting and when does it work best?",
        "ground_truth": "Chain-of-Thought prompting instructs the model to think step by step before answering. It significantly improves reasoning on maths and logic tasks and works best in models with more than 100B parameters.",
    },
    {
        "question": "What is the ReAct pattern in LLM agents?",
        "ground_truth": "ReAct interleaves Reasoning and Acting in a loop: Thought, Action, Observation, repeating until a final answer is reached.",
    },
    {
        "question": "What are the key trade-offs when choosing chunk size in RAG?",
        "ground_truth": "Smaller chunks give higher precision retrieval while larger chunks provide more context per chunk. A common starting point is 512 tokens with 50-token overlap.",
    },
]

# ═══════════════════════════════════════════════════════════════
#  RAG PIPELINE FUNCTIONS
# ═══════════════════════════════════════════════════════════════

def chunk_text(text, title):
    words = text.split()
    chunks, start, idx = [], 0, 0
    while start < len(words):
        end = min(start + CHUNK_SIZE, len(words))
        chunks.append({"source": title, "text": " ".join(words[start:end])})
        if end == len(words):
            break
        start += CHUNK_SIZE - CHUNK_OVERLAP
        idx += 1
    return chunks

def cosine_similarity(a, b):
    a_norm = a / (np.linalg.norm(a) + 1e-10)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-10)
    return b_norm @ a_norm

def retrieve(query, chunks, embeddings, model):
    q_vec = model.encode([query], convert_to_numpy=True)[0]
    scores = cosine_similarity(q_vec, embeddings)
    top_idx = np.argsort(scores)[::-1][:TOP_K]
    return [dict(**chunks[i], score=float(scores[i])) for i in top_idx]

SYSTEM_PROMPT = """You are a precise AI assistant for a RAG demo system.
Answer using ONLY the provided context chunks.
Rules:
- If the context does not contain the answer, say "I don't have enough information in my knowledge base to answer this."
- Cite sources as [Source: title] after relevant sentences.
- Be clear and concise. Use bullet points for multi-part answers.
- Never fabricate information not present in the context."""

def generate_answer(client, question, retrieved):
    context = "\n\n".join(
        f"[Source: {c['source']}]\n{c['text']}" for c in retrieved
    )
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
        temperature=0.0,
    )
    return resp.choices[0].message.content.strip()

EVAL_PROMPT = """You are an expert RAG evaluator. Score on three metrics from 0.0 to 1.0.
Return ONLY valid JSON — no markdown, no extra text.

{
  "faithfulness": <0.0-1.0>,
  "answer_relevancy": <0.0-1.0>,
  "context_recall": <0.0-1.0>,
  "faithfulness_reason": "one sentence",
  "relevancy_reason": "one sentence",
  "recall_reason": "one sentence"
}

faithfulness: Does the answer use ONLY information from the context?
answer_relevancy: Does the answer directly address the question?
context_recall: Does the retrieved context contain what is needed to answer?"""

def evaluate_answer(client, question, answer, context, ground_truth):
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": EVAL_PROMPT},
            {"role": "user",   "content": f"Question: {question}\n\nContext:\n{context}\n\nAnswer:\n{answer}\n\nGround Truth:\n{ground_truth}"},
        ],
        temperature=0.0,
    )
    raw = resp.choices[0].message.content.strip()
    raw = raw.replace("```json", "").replace("```", "").strip()
    return json.loads(raw)

# ═══════════════════════════════════════════════════════════════
#  FLASK APP
# ═══════════════════════════════════════════════════════════════

app = Flask(__name__)
rag_state = {"ready": False}

def init_rag():
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("⚠️  GROQ_API_KEY not set — set it before asking questions.")
        rag_state["ready"] = False
        rag_state["error"] = "GROQ_API_KEY environment variable not set."
        return

    try:
        print("⏳  Loading embedding model...")
        embed_model = SentenceTransformer(EMBED_MODEL)
        print("✓  Embedding model loaded")

        print("⏳  Building knowledge base...")
        all_chunks = []
        for doc in SAMPLE_DOCS:
            all_chunks.extend(chunk_text(doc["content"], doc["title"]))

        texts = [c["text"] for c in all_chunks]
        embeddings = embed_model.encode(
            texts, convert_to_numpy=True, show_progress_bar=False
        )
        print(f"✓  {len(all_chunks)} chunks embedded — shape {embeddings.shape}")

        rag_state["client"]     = Groq(api_key=api_key)
        rag_state["chunks"]     = all_chunks
        rag_state["embeddings"] = embeddings
        rag_state["model"]      = embed_model
        rag_state["ready"]      = True
        print("🚀  RAG system ready!")

    except Exception as e:
        print(f"❌  Init error: {e}")
        rag_state["ready"] = False
        rag_state["error"] = str(e)

@app.route("/")
def index():
    docs = [d["title"] for d in SAMPLE_DOCS]
    num_chunks = len(rag_state.get("chunks", []))
    ready = rag_state.get("ready", False)
    error = rag_state.get("error", "")
    return render_template(
        "index.html",
        docs=docs,
        embed_model=EMBED_MODEL,
        chat_model=CHAT_MODEL,
        chunk_size=CHUNK_SIZE,
        top_k=TOP_K,
        num_chunks=num_chunks,
        ready=ready,
        init_error=error,
    )

@app.route("/api/ask", methods=["POST"])
def ask():
    if not rag_state.get("ready"):
        return jsonify({"error": rag_state.get("error", "System not ready. Check GROQ_API_KEY.")}), 503

    data = request.get_json()
    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({"error": "Please enter a question."}), 400

    try:
        retrieved = retrieve(
            question,
            rag_state["chunks"],
            rag_state["embeddings"],
            rag_state["model"],
        )
        answer = generate_answer(rag_state["client"], question, retrieved)
        sources = [
            {
                "source":  c["source"],
                "score":   round(c["score"], 3),
                "snippet": c["text"][:200] + "...",
            }
            for c in retrieved
        ]
        return jsonify({"answer": answer, "sources": sources})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/evaluate", methods=["POST"])
def evaluate():
    if not rag_state.get("ready"):
        return jsonify({"error": rag_state.get("error", "System not ready.")}), 503

    try:
        results = []
        for eq in EVAL_QUESTIONS:
            retrieved = retrieve(
                eq["question"],
                rag_state["chunks"],
                rag_state["embeddings"],
                rag_state["model"],
            )
            answer  = generate_answer(rag_state["client"], eq["question"], retrieved)
            context = "\n".join(c["text"] for c in retrieved)
            score   = evaluate_answer(
                rag_state["client"],
                eq["question"], answer, context, eq["ground_truth"],
            )
            results.append({
                "question":            eq["question"],
                "answer":              answer,
                "faithfulness":        score["faithfulness"],
                "answer_relevancy":    score["answer_relevancy"],
                "context_recall":      score["context_recall"],
                "faithfulness_reason": score.get("faithfulness_reason", ""),
                "relevancy_reason":    score.get("relevancy_reason", ""),
                "recall_reason":       score.get("recall_reason", ""),
            })

        avg_f   = sum(r["faithfulness"]     for r in results) / len(results)
        avg_r   = sum(r["answer_relevancy"] for r in results) / len(results)
        avg_c   = sum(r["context_recall"]   for r in results) / len(results)
        overall = (avg_f + avg_r + avg_c) / 3

        return jsonify({
            "results": results,
            "summary": {
                "faithfulness":     round(avg_f,   3),
                "answer_relevancy": round(avg_r,   3),
                "context_recall":   round(avg_c,   3),
                "overall":          round(overall, 3),
            },
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/health")
def health():
    return jsonify({"status": "ok", "rag_ready": rag_state.get("ready", False)})

# ═══════════════════════════════════════════════════════════════
#  STARTUP
# ═══════════════════════════════════════════════════════════════
with app.app_context():
    init_rag()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)

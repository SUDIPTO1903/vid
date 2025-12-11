#!/usr/bin/env python3
"""
mindmap_generator.py

Reads transcript.txt, asks OpenAI to produce a mindmap structure (JSON),
then draws and saves a mindmap image (mindmap.png) using matplotlib + networkx.

Usage:
    python mindmap_generator.py

Output:
    - mindmap.png         (visual)
    - mindmap.json        (the JSON structure returned by the model)
"""

import json
import os
import re
from pathlib import Path

from openai import OpenAI
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np

# -------------------- Utilities --------------------

def read_transcript(path="transcript.txt"):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"{path} not found. Run transcription first.")
    return p.read_text(encoding="utf-8").strip()

def extract_json(text):
    """
    Try to extract the first JSON object or array found in `text`.
    Returns string or raises ValueError.
    """
    # attempt naive search for {...} or [...]
    # find first occurrence of '{' and corresponding matching '}' by simple stack scan
    start = None
    for i, ch in enumerate(text):
        if ch == '{' or ch == '[':
            start = i
            break
    if start is None:
        raise ValueError("No JSON object/array start found in the model output.")
    # walk to find matching bracket
    stack = []
    open_to_close = {'{': '}', '[': ']'}
    for i in range(start, len(text)):
        ch = text[i]
        if ch in ('{', '['):
            stack.append(open_to_close[ch])
        elif ch in ('}', ']'):
            if not stack:
                raise ValueError("Malformed JSON - unexpected closing bracket.")
            stack.pop()
            if not stack:
                # found matching end at i
                return text[start:i+1]
    raise ValueError("Could not extract complete JSON from model output.")

# -------------------- OpenAI prompt --------------------

def ask_model_for_mindmap(client: OpenAI, transcript_text: str):
    """
    Sends the transcript to OpenAI and asks for a JSON mindmap structure.
    The model is instructed to return only valid JSON.
    """
    prompt = f"""
You are an assistant that converts a transcript into a structured mind-map JSON.

Input transcript:
---
{transcript_text}
---

Produce a JSON object with this exact schema (only JSON as output, nothing else):

{{
  "central": "Short title for the central topic (one-line)",
  "nodes": [
    {{
      "id": "unique-id-1",
      "label": "Short label for node",
      "summary": "One-sentence explanation (10-25 words)",
      "parent": "id-of-parent-node-or-null"
    }},
    ...
  ],
  "edges": [
    ["id-source","id-target"], ...
  ]
}}

Guidelines:
- Create a concise central title.
- Make ~6-12 nodes (more if transcript is long). Use a hierarchical structure (parent references) to capture major subtopics and sub-subtopics.
- Node IDs must be short and unique (no spaces). Parent for top-level nodes should be the central id or null.
- The 'edges' array should include pairs representing relationships; include edges from central->top nodes.
- Keep labels short (2-4 words). Summaries must be short and clear (one brief sentence).
- IMPORTANT: Return only valid JSON (no extra commentary). If you must include text, wrap it inside the JSON fields.

Return the JSON only.
"""

    resp = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=1000
    )
    return resp.choices[0].message.content

# -------------------- Build and draw mindmap --------------------

def build_graph_from_json(mindmap_json):
    """
    mindmap_json: dict with keys central, nodes (list of dicts), edges (list of [a,b])
    returns networkx.Graph and mapping id->nodeinfo
    """
    nodes = mindmap_json.get("nodes", [])
    edges = mindmap_json.get("edges", [])
    G = nx.Graph()
    id_to_info = {}
    central_id = mindmap_json.get("central_id") if "central_id" in mindmap_json else None

    # If central id isn't explicit, create central node id as "central"
    if central_id is None:
        # find or create central id: we'll create special id "__central__"
        central_id = "__central__"

    # Add central node (label will be stored in id_to_info)
    central_label = mindmap_json.get("central", "Central Topic")
    id_to_info[central_id] = {"label": central_label, "summary": ""}
    G.add_node(central_id)

    # Add nodes
    for n in nodes:
        nid = n.get("id")
        if not nid:
            continue
        label = n.get("label", nid)
        summary = n.get("summary", "")
        id_to_info[nid] = {"label": label, "summary": summary}
        G.add_node(nid)
        # connect to parent if provided
        parent = n.get("parent")
        if parent:
            G.add_edge(nid, parent)
        else:
            # if no parent, connect to central
            G.add_edge(nid, central_id)

    # Add explicit edges
    for e in edges or []:
        if len(e) >= 2:
            a, b = e[0], e[1]
            if a not in G:
                G.add_node(a); id_to_info.setdefault(a, {"label": a, "summary": ""})
            if b not in G:
                G.add_node(b); id_to_info.setdefault(b, {"label": b, "summary": ""})
            G.add_edge(a, b)
    return G, id_to_info, central_id

def draw_mindmap(G, id_to_info, central_id, outpath="mindmap.png"):
    """
    Draws graph G using spring layout but biases central node towards center.
    Saves the image to outpath.
    """
    plt.figure(figsize=(12, 9))
    # compute layout
    # we will set a stronger spring length for edges, and place central node fixed at origin
    try:
        pos = nx.spring_layout(G, k=1.0/np.sqrt(max(1, G.number_of_nodes())), seed=42)
    except Exception:
        pos = nx.random_layout(G, seed=42)

    # move central node to origin for clarity
    if central_id in pos:
        pos[central_id] = np.array([0.0, 0.0])
        # slightly push its neighbors outward
        for nbr in G.neighbors(central_id):
            pos[nbr] = pos.get(nbr, np.random.randn(2)) + np.array([0.8, 0.0])

    # node sizes by degree
    degrees = dict(G.degree())
    node_sizes = [300 + 200 * degrees.get(n, 0) for n in G.nodes()]

    # labels: use id_to_info label
    labels = {n: id_to_info.get(n, {}).get("label", str(n)) for n in G.nodes()}

    # draw edges and nodes
    nx.draw_networkx_edges(G, pos, alpha=0.6, width=1.5)
    nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color="#ffebcd")
    nx.draw_networkx_labels(G, pos, labels, font_size=10)

    # add small summary text near each node (trimmed)
    for n, (x, y) in pos.items():
        summary = id_to_info.get(n, {}).get("summary", "")
        if summary:
            # place summary a little below the node
            plt.text(x, y - 0.06, summary[:120], fontsize=8, ha="center", va="top", wrap=True)

    plt.axis("off")
    plt.title("Mindmap")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    print(f"Saved mindmap image to: {outpath}")

# -------------------- Main --------------------

def main():
    # read transcript
    transcript = read_transcript("transcript.txt")
    api_key = os.getenv("OPENAI_API_KEY") or input("Enter OpenAI API key: ").strip()
    if not api_key:
        print("OpenAI API key required.")
        return
    client = OpenAI(api_key=api_key)

    print("Asking model to create mindmap JSON (this may take a moment)...")
    raw = ask_model_for_mindmap(client, transcript)

    # try to parse JSON from model output
    try:
        json_text = extract_json(raw)
        mindmap = json.loads(json_text)
    except Exception as e:
        print("Failed to extract/parse JSON from model output. Full model output below for debugging:\n")
        print(raw)
        print("\nError:", e)
        return

    # Save JSON
    Path("mindmap.json").write_text(json.dumps(mindmap, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved mindmap JSON to mindmap.json")

    # Build graph
    G, id_to_info, central_id = build_graph_from_json(mindmap)

    # Draw mindmap
    draw_mindmap(G, id_to_info, central_id, outpath="mindmap.png")

    print("Done. Files created: mindmap.json, mindmap.png")

if __name__ == "__main__":
    main()

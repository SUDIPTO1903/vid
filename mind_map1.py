#!/usr/bin/env python3
"""
mindmap_generator.py (adaptive layout, improved visuals)

Reads transcript.txt, asks OpenAI to produce a mindmap structure (JSON),
then draws and saves an improved mindmap image (mindmap.png & mindmap.svg)
using matplotlib + networkx.

Usage:
    python mindmap_generator.py

Output:
    - mindmap.json
    - mindmap.png
    - mindmap.svg
"""

import json
import os
import re
import math
from pathlib import Path

from openai import OpenAI
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Circle
from matplotlib import cm
from matplotlib import colors as mcolors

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
    start = None
    for i, ch in enumerate(text):
        if ch == '{' or ch == '[':
            start = i
            break
    if start is None:
        raise ValueError("No JSON object/array start found in the model output.")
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
                return text[start:i+1]
    raise ValueError("Could not extract complete JSON from model output.")

# -------------------- OpenAI prompt --------------------

def ask_model_for_mindmap(client: OpenAI, transcript_text: str):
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

# -------------------- Build graph (with levels) --------------------

def build_graph_from_json(mindmap_json):
    """
    Returns: Graph G, id_to_info dict, central_id, levels dict (node_id -> level)
    Level 0 = central, 1 = top-level, etc.
    """
    nodes = mindmap_json.get("nodes", [])
    edges = mindmap_json.get("edges", []) or []
    G = nx.Graph()
    id_to_info = {}

    # central
    central_label = mindmap_json.get("central", "Central Topic")
    # choose central id as "__central__" unless model provides one
    central_id = mindmap_json.get("central_id") or "__central__"
    id_to_info[central_id] = {"label": central_label, "summary": ""}
    G.add_node(central_id)

    # add nodes and parent edges
    for n in nodes:
        nid = n.get("id")
        if not nid:
            continue
        label = n.get("label", nid)
        summary = n.get("summary", "")
        parent = n.get("parent")
        id_to_info[nid] = {"label": label, "summary": summary}
        G.add_node(nid)
        # connect to parent if provided else connect to central
        if parent:
            parent_id = parent
            if parent_id not in G:
                G.add_node(parent_id); id_to_info.setdefault(parent_id, {"label": parent_id, "summary": ""})
            G.add_edge(nid, parent_id)
        else:
            G.add_edge(nid, central_id)

    # add explicit edges
    for e in edges:
        if len(e) >= 2:
            a, b = e[0], e[1]
            if a not in G:
                G.add_node(a); id_to_info.setdefault(a, {"label": a, "summary": ""})
            if b not in G:
                G.add_node(b); id_to_info.setdefault(b, {"label": b, "summary": ""})
            G.add_edge(a, b)

    # compute levels using shortest path length from central
    levels = {}
    for n in G.nodes():
        try:
            levels[n] = nx.shortest_path_length(G, source=central_id, target=n)
        except nx.NetworkXNoPath:
            levels[n] = 99

    return G, id_to_info, central_id, levels

# -------------------- Adaptive draw function --------------------

def draw_mindmap(G, id_to_info, central_id, levels, outpath_png="mindmap.png", outpath_svg="mindmap.svg"):
    """
    Improved drawing: adaptively spaces nodes to avoid label overlap.
    """
    total_nodes = G.number_of_nodes()

    # count nodes per level
    max_nodes_in_level = {}
    for n, lvl in levels.items():
        max_nodes_in_level.setdefault(lvl, 0)
        max_nodes_in_level[lvl] += 1
    max_per_level = max(max_nodes_in_level.values()) if max_nodes_in_level else 1

    # compute radius step: increase when levels are crowded
    base_radius = 1.6
    radius_step = base_radius + 0.6 * max(0, (max_per_level - 4) / 4)

    # dynamic figure size
    fig_w = min(20, 8 + 0.25 * total_nodes)
    fig_h = min(16, 6 + 0.2 * total_nodes)
    plt.figure(figsize=(fig_w, fig_h))
    ax = plt.gca()
    ax.set_axis_off()

    # group nodes by level and compute max level
    level_to_nodes = {}
    max_level = 0
    for n, lvl in levels.items():
        level_to_nodes.setdefault(lvl, []).append(n)
        if lvl > max_level:
            max_level = lvl

    # central position
    positions = {central_id: np.array([0.0, 0.0])}

    # helper: angle for a node biased by parent if available
    def bias_angle_by_parent(node, parent):
        if parent and parent in positions:
            parent_pos = positions[parent]
            base_angle = math.atan2(parent_pos[1], parent_pos[0])
            return base_angle + np.random.uniform(-0.6, 0.6)
        return np.random.uniform(0, 2 * math.pi)

    # place nodes level by level with smarter angular spacing
    for lvl in range(1, max_level + 1):
        nodes = level_to_nodes.get(lvl, [])
        n = len(nodes)
        if n == 0:
            continue
        r = radius_step * lvl

        # compute angles:
        angles = []
        parent_map = {}
        for node in nodes:
            parent = None
            for nbr in G.neighbors(node):
                if levels.get(nbr, 999) < lvl:
                    parent = nbr
                    break
            parent_map[node] = parent
            if parent and parent in positions:
                a = bias_angle_by_parent(node, parent)
            else:
                a = 2 * math.pi * (len(angles) / max(1, n))
            angles.append(a)

        # if many nodes, spread angles evenly but keep parent bias
        if n > 1:
            angles = np.array(angles)
            mean_angle = np.mean(angles)
            evenly = mean_angle + (np.linspace(-0.5, 0.5, n) * 2 * np.pi)
            blend = 0.55
            angles = blend * evenly + (1 - blend) * angles
        else:
            angles = np.array(angles)

        # assign positions
        for node, angle in zip(nodes, angles):
            x = r * math.cos(angle)
            y = r * math.sin(angle)
            positions[node] = np.array([x, y])

    # draw curved edges
    for u, v in G.edges():
        p1 = positions.get(u, np.array([0.0, 0.0]))
        p2 = positions.get(v, np.array([0.0, 0.0]))
        vec = p2 - p1
        perp = np.array([-vec[1], vec[0]])
        if np.linalg.norm(perp) > 0:
            perp = perp / np.linalg.norm(perp)
        offset = 0.15 * np.tanh(np.linalg.norm(vec))
        rad = offset * 0.6
        arrow = FancyArrowPatch(posA=tuple(p1), posB=tuple(p2),
                                connectionstyle=f"arc3,rad={rad:.3f}",
                                mutation_scale=8,
                                lw=0.9,
                                color="#666666",
                                alpha=0.9)
        ax.add_patch(arrow)

    # adjust font sizes based on crowding
    label_font = max(7, 12 - int(total_nodes / 15))
    summary_font = max(6, 9 - int(total_nodes / 20))

    # draw nodes and labels; place summaries a bit further out, wrapped
    for n, pos in positions.items():
        x, y = pos
        lvl = levels.get(n, 1)
        node_color = "#FFD166" if n == central_id else mcolors.to_hex(cm.tab10((lvl - 1) % 10))
        # shadow
        shadow = Circle((x + 0.03, y - 0.03), 0.20, color="0.86", zorder=1)
        ax.add_patch(shadow)
        # node circle
        size = 0.18 + 0.01 * max_per_level
        circ = Circle((x, y), size, facecolor=node_color, edgecolor="#333333", lw=1.1, zorder=2)
        ax.add_patch(circ)
        # label (wrap if long)
        label = id_to_info.get(n, {}).get("label", str(n))
        lab = label if len(label) <= 26 else label[:24] + "…"
        ax.text(x, y, lab, ha="center", va="center", fontsize=label_font, fontweight="bold", zorder=3)

        # summary placed outside node
        summary = id_to_info.get(n, {}).get("summary", "")
        if summary:
            max_chars = 40
            wrap_lines = [summary[i:i + max_chars] for i in range(0, min(len(summary), 240), max_chars)]
            summary_text = "\n".join(wrap_lines)
            vec_dir = pos / (np.linalg.norm(pos) + 1e-8)
            offset_dist = size + 0.14 + 0.06 * max(0, max_per_level - 4)
            sx, sy = x + vec_dir[0] * offset_dist, y + vec_dir[1] * offset_dist
            ax.text(sx, sy, summary_text, ha="center", va="center", fontsize=summary_font, color="#222222", alpha=0.95, zorder=3)

    # central node highlight (bigger)
    cx, cy = positions[central_id]
    central_circle = Circle((cx, cy), 0.30 + 0.02 * max_per_level, facecolor="#FFD166", edgecolor="#333333", lw=1.6, zorder=4)
    ax.add_patch(central_circle)
    central_label = id_to_info.get(central_id, {}).get("label", "Central")
    ax.text(cx, cy, central_label, ha="center", va="center", fontsize=label_font + 2, fontweight="heavy", zorder=5)

    # final axes limits and save
    lim = radius_step * (max_level + 1.5)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect('equal', adjustable='box')
    plt.title("Mindmap", fontsize=16, pad=20)
    plt.tight_layout()
    plt.savefig(outpath_png, dpi=300)
    plt.savefig(outpath_svg)
    plt.close()
    print(f"Saved improved mindmap images: {outpath_png}, {outpath_svg}")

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
    G, id_to_info, central_id, levels = build_graph_from_json(mindmap)

    # Draw improved mindmap
    draw_mindmap(G, id_to_info, central_id, levels, outpath_png="mindmap.png", outpath_svg="mindmap.svg")

    print("Done. Files created: mindmap.json, mindmap.png, mindmap.svg")

if __name__ == "__main__":
    main()

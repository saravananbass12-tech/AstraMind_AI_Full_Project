import json
import re
import math
from collections import Counter

import networkx as nx
import streamlit as st
from google.genai import types

# PyVis for Interactive Graph
from pyvis.network import Network
import streamlit.components.v1 as components

# Matplotlib for Bar Chart
import matplotlib.pyplot as plt
import numpy as np

# =========================================================
# 1. AI-Powered Knowledge Graph Builder
# =========================================================

def build_graph(documents, gemini_client=None):
    graph = nx.Graph()

    if not gemini_client:
        _basic_fallback_build(documents, graph)
        return graph

    text_content = ""
    for doc in documents:
        text_content += (doc.get("text", "") if isinstance(doc, dict) else str(doc)) + "\n"
    
    text_content = text_content[:5000]

    prompt = f"""
    Analyze the text and extract a clean Knowledge Graph with a cycle/flow.
    Select ONLY the top 10 most important entities and connect them in a meaningful sequence or cycle (like a lifecycle).
    Do NOT connect every entity to every other entity. Maximum 15 edges.
    
    Return ONLY a valid JSON object with two lists: "nodes" and "edges".
    Node format: {{"id": "EntityName", "type": "Concept/Technology/Data"}}
    Edge format: {{"source": "Entity1", "target": "Entity2", "relation": "next_step/uses/part_of"}}
    
    Text:
    {text_content}
    """

    try:
        response = gemini_client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
            )
        )
        
        data = json.loads(response.text)
        
        for node in data.get("nodes", []):
            graph.add_node(node["id"], type=node.get("type", "Concept"), frequency=1)
            
        for edge in data.get("edges", []):
            source, target = edge["source"], edge["target"]
            if graph.has_node(source) and graph.has_node(target):
                if not graph.has_edge(source, target):
                    graph.add_edge(source, target, relation=edge.get("relation", ""), weight=1)
                    
    except Exception as e:
        _basic_fallback_build(documents, graph)

    return graph

# =========================================================
# 2. Fallback Method (Circular Flow)
# =========================================================

def _basic_fallback_build(documents, graph):
    STOPWORDS = set("the and for that with from this have into about your their there which while where when what how why are was were been being has had can could should would will shall not but also than then them they you our use using used based model models data system systems research paper papers".split())
    
    all_counts = Counter()
    for doc in documents:
        text = doc.get("text", "") if isinstance(doc, dict) else str(doc)
        words = re.findall(r"[A-Za-z][A-Za-z0-9-]{3,}", text.lower())
        all_counts.update([w for w in words if w not in STOPWORDS])

    top_terms = [word for word, _ in all_counts.most_common(10)]
    
    for term in top_terms:
        graph.add_node(term.upper(), type="Word", frequency=all_counts[term])
    
    # வட்ட வடிவில் (Cycle) இணைப்புகளை உருவாக்கு
    for i in range(len(top_terms)):
        first = top_terms[i].upper()
        second = top_terms[(i + 1) % len(top_terms)].upper()
        graph.add_edge(first, second, relation="", weight=1)

# =========================================================
# 3. Helper Functions
# =========================================================

def graph_summary(graph):
    return f"Knowledge graph contains {graph.number_of_nodes()} concepts and {graph.number_of_edges()} relationships."

def graph_statistics(graph):
    density = 0
    if graph.number_of_nodes() > 1:
        density = round(nx.density(graph), 3)
        
    return {
        "concepts": graph.number_of_nodes(),
        "relationships": graph.number_of_edges(),
        "components": nx.number_connected_components(graph) if graph.number_of_nodes() else 0,
        "density": density
    }

def get_top_concepts(graph, limit=10):
    concepts = sorted(graph.nodes(data=True), key=lambda item: item[1].get("frequency", 0), reverse=True)
    return [{"Concept": node, "Type": data.get("type", "Concept"), "Frequency": data.get("frequency", 0)} for node, data in concepts[:limit]]

def get_top_relationships(graph, limit=10):
    relationships = sorted(graph.edges(data=True), key=lambda item: item[2].get("weight", 0), reverse=True)
    return [{"From": first, "To": second, "Relation": data.get("relation", ""), "Weight": data.get("weight", 0)} for first, second, data in relationships[:limit]]

# =========================================================
# 4. Interactive Visualization (Circular Flow - Clean)
# =========================================================

def show_graph(graph):
    if graph.number_of_nodes() == 0:
        st.info("No concepts available.")
        return

    net = Network(height="650px", width="100%", bgcolor="#050814", font_color="#ffffff", directed=True)
    
    net.set_options("""
    var options = {
      "physics": {
        "enabled": false
      },
      "edges": {
        "arrows": {
          "to": {
            "enabled": true,
            "scaleFactor": 1.5
          }
        },
        "smooth": {
          "enabled": false
        },
        "color": "#3b82f6",
        "width": 2
      },
      "nodes": {
        "shape": "box",
        "font": {
          "size": 16,
          "color": "#ffffff",
          "face": "Inter",
          "bold": true
        },
        "borderWidth": 2,
        "color": {
          "background": "#111424",
          "border": "#60a5fa",
          "highlight": {
            "background": "#1d4ed8",
            "border": "#ffffff"
          }
        },
        "margin": 15,
        "widthConstraint": {
          "maximum": 150
        }
      }
    }
    """)

    nodes = list(graph.nodes())
    num_nodes = len(nodes)
    radius = 250
    
    for i, node in enumerate(nodes):
        angle = 2 * math.pi * i / num_nodes - math.pi / 2
        x = radius * math.cos(angle)
        y = radius * math.sin(angle)
        
        net.add_node(
            node,
            label=node.upper(),
            x=x, y=y,
            physics=False,
            shape="box",
            font={"size": 14, "color": "#ffffff", "bold": True}
        )

    for source, target, data in graph.edges(data=True):
        net.add_edge(
            source, target,
            arrows="to",
            color="#3b82f6",
            width=2
        )

    try:
        path = "/tmp"
        net.save_graph(f"{path}/graph.html")
        HtmlFile = open(f"{path}/graph.html", 'r', encoding='utf-8')
        components.html(HtmlFile.read(), height=650, scrolling=True)
    except Exception as e:
        st.error(f"Error rendering graph: {e}")

# =========================================================
# 5. Power BI Style Bar Chart
# =========================================================

def show_bar_chart(graph):
    """முக்கிய கான்செப்ட்களை வண்ணமயமான பார் சார்ட் ஆகக் காட்டும்."""
    if graph.number_of_nodes() == 0:
        return

    concepts = get_top_concepts(graph, limit=7)
    if not concepts:
        return

    names = [c["Concept"].upper() for c in concepts]
    values = [c["Frequency"] for c in concepts]
    
    # வண்ணங்கள் (படத்தில் உள்ளது போல)
    colors = ["#4f6ef7", "#22c55e", "#e11d48", "#a855f7", "#f59e0b", "#14b8a6", "#9ca3af"]

    fig, ax = plt.subplots(figsize=(10, 5), facecolor="#111424")
    ax.set_facecolor("#111424")

    bars = ax.bar(names, values, color=colors[:len(names)], edgecolor="#ffffff", linewidth=0.5)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(values) * 0.02,
            str(value),
            ha="center",
            va="bottom",
            color="#ffffff",
            fontsize=10,
            fontweight="bold"
        )

    ax.set_title("Top Concepts in Knowledge Graph", color="#ffffff", fontsize=16, fontweight="bold")
    ax.tick_params(axis="x", labelrotation=45, colors="#cbd5e1")
    ax.tick_params(axis="y", colors="#cbd5e1")
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#475569')
    ax.spines['bottom'].set_color('#475569')
    ax.grid(axis='y', color='#1e293b', linestyle='--', alpha=0.5)

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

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
    Analyze the text and extract a concise Knowledge Graph.
    Select ONLY the top 15 most important entities and their direct relationships.
    Do not connect every entity to every other entity.
    
    Return ONLY a valid JSON object with two lists: "nodes" and "edges".
    Node format: {{"id": "EntityName", "type": "Concept/Technology/Data"}}
    Edge format: {{"source": "Entity1", "target": "Entity2", "relation": "is_a/uses/related_to"}}
    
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
                if graph.has_edge(source, target):
                    graph[source][target]["weight"] += 1
                else:
                    graph.add_edge(source, target, relation=edge.get("relation", "related"), weight=1)
                    
    except Exception as e:
        _basic_fallback_build(documents, graph)

    return graph

# =========================================================
# 2. Fallback Method (AI வேலை செய்யவில்லை என்றால்)
# =========================================================

def _basic_fallback_build(documents, graph):
    STOPWORDS = set("the and for that with from this have into about your their there which while where when what how why are was were been being has had can could should would will shall not but also than then them they you our use using used based model models data system systems research paper papers".split())
    
    all_counts = Counter()
    for doc in documents:
        text = doc.get("text", "") if isinstance(doc, dict) else str(doc)
        words = re.findall(r"[A-Za-z][A-Za-z0-9-]{3,}", text.lower())
        all_counts.update([w for w in words if w not in STOPWORDS])

    top_terms = [word for word, _ in all_counts.most_common(15)]
    
    for term in top_terms:
        graph.add_node(term, type="Word", frequency=all_counts[term])
    
    for doc in documents:
        text = doc.get("text", "") if isinstance(doc, dict) else str(doc)
        words = re.findall(r"[A-Za-z][A-Za-z0-9-]{3,}", text.lower())
        doc_terms = [w for w in words if w in top_terms]
        for i in range(len(doc_terms) - 1):
            first, second = doc_terms[i], doc_terms[i+1]
            if first != second:
                if graph.has_edge(first, second):
                    graph[first][second]["weight"] += 1
                else:
                    graph.add_edge(first, second, weight=1)

    graph.remove_nodes_from(list(nx.isolates(graph)))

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
    return [{"From": first, "To": second, "Relation": data.get("relation", "related"), "Weight": data.get("weight", 0)} for first, second, data in relationships[:limit]]

# =========================================================
# 4. Interactive Visualization (Circular Layout + Arrows)
# =========================================================

def show_graph(graph):
    if graph.number_of_nodes() == 0:
        st.info("No concepts available.")
        return

    # PyVis நெட்வொர்க்கை உருவாக்குதல் (Directed = அம்புக்குறிகளுக்கு)
    net = Network(height="650px", width="100%", bgcolor="#050814", font_color="#ffffff", directed=True)
    
    # ✅ Circular Layout + Arrow Settings
    net.set_options("""
    var options = {
      "layout": {
        "hierarchical": {
          "enabled": false
        }
      },
      "physics": {
        "enabled": false
      },
      "edges": {
        "arrows": {
          "to": {
            "enabled": true,
            "scaleFactor": 1.2
          }
        },
        "smooth": {
          "type": "curvedCW",
          "roundness": 0.2
        },
        "color": {
          "color": "#60a5fa",
          "highlight": "#ffffff"
        },
        "width": 2
      },
      "nodes": {
        "shape": "box",
        "font": {
          "size": 16,
          "color": "#ffffff",
          "face": "Inter"
        },
        "borderWidth": 2,
        "color": {
          "background": "#1e293b",
          "border": "#3b82f6",
          "highlight": {
            "background": "#1d4ed8",
            "border": "#93c5fd"
          }
        },
        "margin": 12,
        "widthConstraint": {
          "maximum": 180
        }
      }
    }
    """)

    # ✅ வட்ட வடிவில் முனைகளை (Nodes) வரிசைப்படுத்துதல்
    nodes = list(graph.nodes())
    num_nodes = len(nodes)
    
    radius = 250  # வட்டத்தின் ஆரம்
    
    for i, node in enumerate(nodes):
        angle = 2 * math.pi * i / num_nodes - math.pi / 2
        x = radius * math.cos(angle)
        y = radius * math.sin(angle)
        
        node_data = graph.nodes[node]
        node_type = node_data.get("type", "Concept")
        
        color_map = {"Concept": "#3b82f6", "Technology": "#8b5cf6", "Data": "#10b981", "Word": "#64748b"}
        bg_color = color_map.get(node_type, "#1e293b")
        
        net.add_node(
            node,
            label=node.upper(),
            x=x, y=y,
            physics=False,
            color={"background": bg_color, "border": "#60a5fa"},
            font={"size": 14, "color": "#ffffff"}
        )

    # ✅ அம்புக்குறிகளுடன் இணைப்புகளைச் சேர்க்க (Edges)
    for source, target, data in graph.edges(data=True):
        relation = data.get("relation", "related_to")
        net.add_edge(
            source, target,
            label=relation.replace("_", " ").title(),
            title=relation,
            arrows="to",
            color="#60a5fa"
        )

    # HTML-ஐ Streamlit-ல் காட்டுதல்
    try:
        path = "/tmp"
        net.save_graph(f"{path}/graph.html")
        HtmlFile = open(f"{path}/graph.html", 'r', encoding='utf-8')
        components.html(HtmlFile.read(), height=650, scrolling=True)
    except Exception as e:
        st.error(f"Error rendering graph: {e}")

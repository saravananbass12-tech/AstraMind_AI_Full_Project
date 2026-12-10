import json
import re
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

    # AI-க்கு நேரடியாகச் சொல்லிவிடுவோம்: "நீ எப்போதும் 10-20 முக்கியமான கருத்துகளை மட்டும் எடு"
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
        # சரியான Model பெயர்
        response = gemini_client.models.generate_content(
            model="models/gemini-1.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
            )
        )
        
        data = json.loads(response.text)
        
        # முனைகளைச் சேர்த்தல்
        for node in data.get("nodes", []):
            graph.add_node(node["id"], type=node.get("type", "Concept"), frequency=1)
            
        # இணைப்புகளைச் சேர்த்தல்
        for edge in data.get("edges", []):
            source, target = edge["source"], edge["target"]
            if graph.has_node(source) and graph.has_node(target):
                if graph.has_edge(source, target):
                    graph[source][target]["weight"] += 1
                else:
                    graph.add_edge(source, target, relation=edge.get("relation", "related"), weight=1)
                    
    except Exception as e:
        # ஒருவேளை AI வேலை செய்யவில்லை என்றால் தான் Fallback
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
        # தேவையற்ற இணைப்புகளைத் தவிர்க்க, அருகருகே உள்ள வார்த்தைகளை மட்டும் இணைக்கவும்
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
    # ✅ Density 1.0 வராமல் இருக்க, அதைச் சரியாகக் கணக்கிடுங்கள்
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
# 4. Interactive Visualization (PyVis)
# =========================================================

def show_graph(graph):
    if graph.number_of_nodes() == 0:
        st.info("No concepts available.")
        return

    net = Network(height="600px", width="100%", bgcolor="#050814", font_color="#ffffff", directed=False)
    
    # Physics Settings (முனைகள் சரியாகப் பரவ)
    net.set_options("""
    var options = {
      "physics": {
        "forceAtlas2Based": {"gravitationalConstant": -100, "centralGravity": 0.01, "springLength": 200, "springConstant": 0.08},
        "maxVelocity": 50, "solver": "forceAtlas2Based", "timestep": 0.35, "stabilization": {"iterations": 150}
      },
      "edges": {"smooth": {"type": "continuous"}}
    }
    """)

    # வண்ணங்கள்
    color_map = {"Concept": "#ef4444", "Technology": "#3b82f6", "Data": "#10b981", "Person": "#f59e0b", "Word": "#8b5cf6"}

    for node, data in graph.nodes(data=True):
        node_type = data.get("type", "Concept")
        color = color_map.get(node_type, "#64748b")
        size = 15 + (data.get("frequency", 1) * 3)
        
        net.add_node(node, label=node, title=f"Type: {node_type}", color=color, size=size, font={"size": 14, "color": "#ffffff"})

    for source, target, data in graph.edges(data=True):
        weight = data.get("weight", 1)
        relation = data.get("relation", "related")
        net.add_edge(source, target, value=weight, title=relation, color="#64748b", width=1 + (weight * 0.5))

    try:
        path = "/tmp"
        net.save_graph(f"{path}/graph.html")
        HtmlFile = open(f"{path}/graph.html", 'r', encoding='utf-8')
        components.html(HtmlFile.read(), height=600, scrolling=True)
    except Exception as e:
        st.error(f"Error: {e}")

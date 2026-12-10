import json
import re
from collections import Counter

import networkx as nx
import matplotlib.pyplot as plt
import streamlit as st
from google.genai import types

# =========================================================
# 1. AI-Powered Knowledge Graph Builder
# =========================================================

def build_graph(documents, gemini_client=None):
    """
    Gemini AI-ஐப் பயன்படுத்தி ஆவணங்களில் இருந்து 
    Entities மற்றும் Relationships-ஐ பிரித்தெடுத்து Graph உருவாக்குதல்.
    """
    graph = nx.Graph()

    if not gemini_client:
        # AI Client இல்லை என்றால், நேரடியாக Fallback-க்கு செல்
        _basic_fallback_build(documents, graph)
        return graph

    # ஆவணங்களின் உரையை ஒன்றாக இணைத்தல் (அதிகபட்சம் 5000 எழுத்துக்கள்)
    text_content = ""
    for doc in documents:
        text_content += (doc.get("text", "") if isinstance(doc, dict) else str(doc)) + "\n"
    
    text_content = text_content[:5000] # API லிமிட் காரணமாக

    prompt = f"""
    Analyze the following text and extract a Knowledge Graph.
    Return ONLY a valid JSON object with two lists: "nodes" and "edges".
    
    Node format: {{"id": "EntityName", "type": "Concept/Person/Technology"}}
    Edge format: {{"source": "Entity1", "target": "Entity2", "relation": "relates_to/uses/is_a"}}
    
    Text:
    {text_content}
    """

    try:
        # Gemini-ஐ அழைத்து JSON பெறுதல் (model பெயர் சரிசெய்யப்பட்டுள்ளது)
        response = gemini_client.models.generate_content(
            model="models/gemini-1.5-flash", 
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
            )
        )
        
        # JSON-ஐ படித்தல்
        data = json.loads(response.text)
        
        # முனைகளை (Nodes) சேத்துதல்
        for node in data.get("nodes", []):
            graph.add_node(
                node["id"], 
                type=node.get("type", "Concept"), 
                frequency=1
            )
            
        # இணைப்புகளை (Edges) சேர்த்தல்
        for edge in data.get("edges", []):
            source = edge["source"]
            target = edge["target"]
            
            if graph.has_node(source) and graph.has_node(target):
                if graph.has_edge(source, target):
                    graph[source][target]["weight"] += 1
                else:
                    graph.add_edge(
                        source, target, 
                        relation=edge.get("relation", "related"),
                        weight=1
                    )
                    
    except Exception as e:
        # AI தோல்வியடைந்தால், பழைய முறையில் (Fallback) வார்த்தைகளைப் பயன்படுத்துதல்
        # st.warning(f"AI Graph extraction failed. Using fallback method. Error: {e}")
        _basic_fallback_build(documents, graph)

    return graph


# =========================================================
# 2. Fallback Method (AI வேலை செய்யவில்லை என்றால்)
# =========================================================

def _basic_fallback_build(documents, graph):
    """AI வேலை செய்யவில்லை என்றால், வார்த்தைகளை வைத்து கிராப் உருவாக்கும்."""
    
    STOPWORDS = set("""
    the and for that with from this have into about your their there
    which while where when what how why are was were been being has
    had can could should would will shall not but also than then them
    they you our use using used based model models data system systems
    research paper papers
    """.split())
    
    all_counts = Counter()
    for doc in documents:
        text = doc.get("text", "") if isinstance(doc, dict) else str(doc)
        words = re.findall(r"[A-Za-z][A-Za-z0-9-]{3,}", text.lower())
        all_counts.update([w for w in words if w not in STOPWORDS])

    # அதிகம் வரும் 30 வார்த்தைகளை மட்டும் எடு
    top_terms = [word for word, _ in all_counts.most_common(30)]
    
    for term in top_terms:
        graph.add_node(term, type="Word", frequency=all_counts[term])
    
    # வார்த்தைகளுக்கு இடையேயான தொடர்புகளை உருவாக்கு
    for doc in documents:
        text = doc.get("text", "") if isinstance(doc, dict) else str(doc)
        words = re.findall(r"[A-Za-z][A-Za-z0-9-]{3,}", text.lower())
        doc_terms = [w for w in words if w in top_terms]
        
        for i, first in enumerate(doc_terms):
            for second in doc_terms[i + 1:]:
                if first != second:
                    if graph.has_edge(first, second):
                        graph[first][second]["weight"] += 1
                    else:
                        graph.add_edge(first, second, weight=1)

    # தனிமையான முனைகளை (Isolated nodes) நீக்கு
    graph.remove_nodes_from(list(nx.isolates(graph)))


# =========================================================
# 3. Helper Functions (Statistics & Top Data)
# =========================================================

def graph_summary(graph):
    return (
        f"Knowledge graph contains "
        f"{graph.number_of_nodes()} concepts and "
        f"{graph.number_of_edges()} relationships."
    )


def graph_statistics(graph):
    return {
        "concepts": graph.number_of_nodes(),
        "relationships": graph.number_of_edges(),
        "components": nx.number_connected_components(graph) if graph.number_of_nodes() else 0,
        "density": round(nx.density(graph), 3) if graph.number_of_nodes() > 1 else 0
    }


def get_top_concepts(graph, limit=10):
    concepts = sorted(graph.nodes(data=True), key=lambda item: item[1].get("frequency", 0), reverse=True)
    return [{"concept": node, "type": data.get("type", "Concept")} for node, data in concepts[:limit]]


def get_top_relationships(graph, limit=10):
    relationships = sorted(graph.edges(data=True), key=lambda item: item[2].get("weight", 0), reverse=True)
    return [{"concept_1": first, "concept_2": second, "relation": data.get("relation", "related"), "weight": data.get("weight", 0)} for first, second, data in relationships[:limit]]


# =========================================================
# 4. Visualization (Dark Theme Graph)
# =========================================================

def show_graph(graph):
    if graph.number_of_nodes() == 0:
        st.info("No concepts available. Upload and index documents first.")
        return

    # நியான் டார்க் தீம்
    fig, ax = plt.subplots(figsize=(12, 8), facecolor='#050814')
    ax.set_facecolor('#050814')

    positions = nx.spring_layout(graph, seed=42, k=0.8)

    # முனைகளின் வண்ணம் அவற்றின் வகையைப் (Type) பொருத்து மாறும்
    color_map = {"Concept": "#3b82f6", "Technology": "#8b5cf6", "Person": "#10b981", "Word": "#64748b"}
    node_colors = [color_map.get(graph.nodes[node].get("type", "Concept"), "#3b82f6") for node in graph.nodes()]

    # முனைகளின் அளவு (இணைப்புகளின் எண்ணிக்கையைப் பொருத்து)
    node_sizes = [1000 + len(graph[node]) * 200 for node in graph.nodes()]
    edge_widths = [0.5 + graph[u][v].get("weight", 1) * 0.5 for u, v in graph.edges()]

    # வரைதல்
    nx.draw_networkx_nodes(graph, positions, node_size=node_sizes, node_color=node_colors, edgecolors='#ffffff', linewidths=1.5, ax=ax)
    nx.draw_networkx_edges(graph, positions, width=edge_widths, edge_color='#475569', alpha=0.6, ax=ax)
    nx.draw_networkx_labels(graph, positions, font_size=9, font_color='#f8fafc', font_family='sans-serif', ax=ax)

    ax.set_title("AstraMind AI - Intelligent Knowledge Graph", color='#60a5fa', fontsize=16, fontweight='bold', pad=20)
    ax.axis("off")

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

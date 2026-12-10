import re
from collections import Counter

import networkx as nx
import matplotlib.pyplot as plt
import streamlit as st


STOPWORDS = set("""
the and for that with from this have into about your their there
which while where when what how why are was were been being has
had can could should would will shall not but also than then them
they you our use using used based model models data system systems
research paper papers
""".split())


def build_graph(documents, max_nodes=40):
    """
    ஆவணங்களில் இருந்து கான்செப்ட்களை எடுத்து கிராப் உருவாக்கும்.
    max_nodes மூலம் அதிகம் இணைக்கப்பட்ட முனைகளை மட்டும் வைத்துக்கொள்ளலாம்.
    """
    graph = nx.Graph()

    # 1. அனைத்து ஆவணங்களில் இருந்தும் வார்த்தைகளைச் சேகரித்தல்
    all_counts = Counter()
    
    for doc in documents:
        if isinstance(doc, dict):
            text = doc.get("text", "")
        else:
            text = str(doc)

        words = re.findall(r"[A-Za-z][A-Za-z0-9-]{3,}", text.lower())
        
        # பொதுவான வார்த்தைகளை நீக்குதல்
        valid_words = [word for word in words if word not in STOPWORDS]
        all_counts.update(valid_words)

    # 2. அதிகம் வரும் வார்த்தைகளை மட்டும் முனைகளாக (Nodes) எடுத்தல்
    top_terms = [word for word, _ in all_counts.most_common(max_nodes)]

    for term in top_terms:
        graph.add_node(term, frequency=all_counts[term])

    # 3. முனைகளுக்கு இடையேயான தொடர்புகளை உருவாக்குதல்
    for doc in documents:
        if isinstance(doc, dict):
            text = doc.get("text", "")
        else:
            text = str(doc)

        words = re.findall(r"[A-Za-z][A-Za-z0-9-]{3,}", text.lower())
        doc_terms = [w for w in words if w in top_terms]
        
        for i, first in enumerate(doc_terms):
            for second in doc_terms[i + 1:]:
                if first != second:
                    if graph.has_edge(first, second):
                        graph[first][second]["weight"] += 1
                    else:
                        graph.add_edge(first, second, weight=1)

    # அதிகம் இணைக்கப்படாத முனைகளை நீக்குதல் (Isolated nodes)
    graph.remove_nodes_from(list(nx.isolates(graph)))
    
    return graph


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
    return [{"concept": node, "frequency": data.get("frequency", 0)} for node, data in concepts[:limit]]


def get_top_relationships(graph, limit=10):
    relationships = sorted(graph.edges(data=True), key=lambda item: item[2].get("weight", 0), reverse=True)
    return [{"concept_1": first, "concept_2": second, "weight": data.get("weight", 0)} for first, second, data in relationships[:limit]]


def show_graph(graph):
    if graph.number_of_nodes() == 0:
        st.info("No concepts available. Upload and index documents first.")
        return

    # இருண்ட பின்னணிக்கு ஏற்றவாறு Figure உருவாக்குதல்
    fig, ax = plt.subplots(figsize=(12, 8), facecolor='#050814')
    ax.set_facecolor('#050814')

    positions = nx.spring_layout(graph, seed=42, k=0.8)

    # முனைகளின் அளவு (Node Size)
    node_sizes = [800 + graph.nodes[node].get("frequency", 1) * 50 for node in graph.nodes()]
    
    # இணைப்புகளின் தடிமன் (Edge Width)
    edge_widths = [0.5 + graph[u][v].get("weight", 1) * 0.5 for u, v in graph.edges()]

    # முனைகளை வரைதல் (Nodes) - நீல நிறம்
    nx.draw_networkx_nodes(
        graph, positions,
        node_size=node_sizes,
        node_color='#3b82f6',
        edgecolors='#60a5fa',
        linewidths=2,
        ax=ax
    )

    # இணைப்புகளை வரைதல் (Edges) - சாம்பல் நிறம்
    nx.draw_networkx_edges(
        graph, positions,
        width=edge_widths,
        edge_color='#475569',
        alpha=0.6,
        ax=ax
    )

    # முனைகளின் பெயர்களை வரைதல் (Labels) - வெள்ளை நிற எழுத்துக்கள்
    nx.draw_networkx_labels(
        graph, positions,
        font_size=9,
        font_color='#f8fafc',
        font_family='sans-serif',
        ax=ax
    )

    ax.set_title("AstraMind AI - Knowledge Graph", color='#60a5fa', fontsize=16, fontweight='bold', pad=20)
    ax.axis("off")

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

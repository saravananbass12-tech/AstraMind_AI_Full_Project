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


def build_graph(documents):
    graph = nx.Graph()

    for doc in documents:
        if isinstance(doc, dict):
            text = doc.get("text", "")
        else:
            text = str(doc)

        words = re.findall(
            r"[A-Za-z][A-Za-z0-9-]{3,}",
            text.lower()
        )

        counts = Counter(
            word for word in words
            if word not in STOPWORDS
        )

        terms = [word for word, _ in counts.most_common(20)]

        for term in terms:
            if graph.has_node(term):
                graph.nodes[term]["frequency"] += counts[term]
            else:
                graph.add_node(
                    term,
                    frequency=counts[term]
                )

        for i, first in enumerate(terms):
            for second in terms[i + 1:]:
                if graph.has_edge(first, second):
                    graph[first][second]["weight"] += 1
                else:
                    graph.add_edge(
                        first,
                        second,
                        weight=1
                    )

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
        "components": nx.number_connected_components(graph)
        if graph.number_of_nodes() else 0,
        "density": round(nx.density(graph), 3)
        if graph.number_of_nodes() > 1 else 0
    }


def get_top_concepts(graph, limit=10):
    concepts = sorted(
        graph.nodes(data=True),
        key=lambda item: item[1].get("frequency", 0),
        reverse=True
    )

    return [
        {
            "concept": node,
            "frequency": data.get("frequency", 0)
        }
        for node, data in concepts[:limit]
    ]


def get_top_relationships(graph, limit=10):
    relationships = sorted(
        graph.edges(data=True),
        key=lambda item: item[2].get("weight", 0),
        reverse=True
    )

    return [
        {
            "concept_1": first,
            "concept_2": second,
            "weight": data.get("weight", 0)
        }
        for first, second, data in relationships[:limit]
    ]


def show_graph(graph):
    if graph.number_of_nodes() == 0:
        st.info("No concepts available. Upload and index documents first.")
        return

    fig, ax = plt.subplots(figsize=(12, 7))

    positions = nx.spring_layout(
        graph,
        seed=42,
        k=0.8
    )

    node_sizes = [
        500 + graph.nodes[node].get("frequency", 1) * 30
        for node in graph.nodes()
    ]

    edge_widths = [
        0.5 + graph[u][v].get("weight", 1) * 0.3
        for u, v in graph.edges()
    ]

    nx.draw_networkx_nodes(
        graph,
        positions,
        node_size=node_sizes,
        ax=ax
    )

    nx.draw_networkx_edges(
        graph,
        positions,
        width=edge_widths,
        alpha=0.5,
        ax=ax
    )

    nx.draw_networkx_labels(
        graph,
        positions,
        font_size=8,
        ax=ax
    )

    ax.set_title("AstraMind AI - Knowledge Graph")
    ax.axis("off")

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

import os
import requests
import xml.etree.ElementTree as ET

from dotenv import load_dotenv

load_dotenv()


# ======================================================
# ARXIV RESEARCH SEARCH
# ======================================================

def search_arxiv(query, max_results=8):

    if not query or not query.strip():
        return []

    url = "https://export.arxiv.org/api/query"

    params = {
        "search_query": f"all:{query.strip()}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
    }

    response = requests.get(
        url,
        params=params,
        timeout=25
    )

    response.raise_for_status()

    root = ET.fromstring(response.text)

    namespace = {
        "a": "http://www.w3.org/2005/Atom"
    }

    results = []

    for entry in root.findall(
        "a:entry",
        namespace
    ):

        title = entry.findtext(
            "a:title",
            default="",
            namespaces=namespace
        )

        summary = entry.findtext(
            "a:summary",
            default="",
            namespaces=namespace
        )

        paper_url = entry.findtext(
            "a:id",
            default="",
            namespaces=namespace
        )

        authors = [
            author.findtext(
                "a:name",
                default="",
                namespaces=namespace
            )
            for author in entry.findall(
                "a:author",
                namespace
            )
        ]

        results.append({

            "title": title.strip().replace("\n", " "),

            "summary": summary.strip(),

            "url": paper_url.strip(),

            "authors": ", ".join(authors),

            "source": "arXiv"

        })

    return results


# ======================================================
# SEMANTIC SCHOLAR RESEARCH SEARCH
# ======================================================

def search_semantic_scholar(query, limit=8):

    if not query or not query.strip():
        return []

    url = (
        "https://api.semanticscholar.org/"
        "graph/v1/paper/search"
    )

    params = {

        "query": query.strip(),

        "limit": limit,

        "fields": (
            "title,abstract,year,authors,url"
        )

    }

    response = requests.get(
        url,
        params=params,
        timeout=25
    )

    response.raise_for_status()

    data = response.json().get(
        "data",
        []
    )

    results = []

    for item in data:

        authors = [
            author.get("name", "")
            for author in item.get(
                "authors",
                []
            )[:5]
        ]

        results.append({

            "title": item.get(
                "title"
            ) or "Untitled",

            "summary": item.get(
                "abstract"
            ) or "No abstract available.",

            "year": item.get("year"),

            "url": item.get("url") or "",

            "authors": ", ".join(authors),

            "source": "Semantic Scholar"

        })

    return results


# ======================================================
# AI RESEARCH REPORT GENERATION
# ======================================================

def research_topic(client, topic):

    if not topic or not topic.strip():

        return "Please enter a research topic."

    prompt = f"""
You are AstraMind AI, an intelligent
academic research assistant.

Generate a structured research report
about the following topic:

TOPIC:
{topic.strip()}

Use the following structure:

1. Research Title

2. Introduction

3. Problem Statement

4. Research Objectives

5. Existing Technologies

6. Proposed Methodology

7. Technologies and Tools

8. Applications

9. Advantages

10. Challenges and Limitations

11. Future Scope

12. Conclusion

Instructions:

- Use professional academic language.
- Explain each section clearly.
- Use headings and bullet points.
- Include relevant technical concepts.
- Do not invent research papers or citations.
- Clearly distinguish established facts
  from proposed ideas.
"""

    try:

        response = client.models.generate_content(

            model=os.getenv(
                "GEMINI_MODEL",
                "gemini-3.5-flash-lite"
            ),

            contents=prompt

        )

        return response.text or (
            "No research report was generated."
        )

    except Exception as error:

        raise RuntimeError(
            f"AI research report generation failed: {error}"
        ) from error
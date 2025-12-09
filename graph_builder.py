import networkx as nx
import pandas as pd
from typing import Any, Dict

def build_knowledge_graph(df_triples: pd.DataFrame) -> nx.DiGraph:
    """
    Constructs a directed NetworkX knowledge graph from a DataFrame of triples.
    """
    if df_triples.empty:
        return nx.DiGraph()

    G = nx.DiGraph()

    for _, row in df_triples.iterrows():
        entity_1 = row['Entity_1']
        relation = row['Relation']
        entity_2 = row['Entity_2']

        G.add_node(entity_1, type='Entity')
        G.add_node(entity_2, type='Entity')
        G.add_edge(entity_1, entity_2, relation=relation)
    
    return G

def get_graph_stats(G: nx.DiGraph) -> Dict[str, Any]:
    """Calculates key statistics for the Admin Dashboard."""
    if G.number_of_nodes() == 0:
        return {"nodes": 0, "edges": 0, "top_entities": []}

    degree_centrality = nx.degree_centrality(G)
    top_entities = sorted(degree_centrality.items(), key=lambda item: item[1], reverse=True)[:5]

    return {
        "nodes": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "top_entities": [{"entity": k, "score": v} for k, v in top_entities]
    }

def merge_nodes(G: nx.DiGraph, source_node: str, target_node: str) -> bool:
    """
    Merges a source node into a target node. All edges incident to the source_node 
    are redirected to the target_node, and the source_node is then removed.
    """
    if not G.has_node(source_node) or not G.has_node(target_node):
        return False

    try:
        # Redirect incoming edges
        for predecessor, _, data in G.in_edges(source_node, data=True):
            if predecessor != target_node:
                G.add_edge(predecessor, target_node, **data)

        # Redirect outgoing edges
        for _, successor, data in G.out_edges(source_node, data=True):
            if successor != target_node:
                G.add_edge(target_node, successor, **data)

        G.remove_node(source_node)
        return True
    except Exception as e:
        print(f"Error merging nodes: {e}")
        return False
import streamlit as st
import pandas as pd
import networkx as nx
import time
import os
from pyvis.network import Network
from typing import Any, Dict

# --- Import YOUR custom AI-KnowMap Modules ---
from data_loader import load_and_preprocess
from nlp_pipeline import extract_entities_relations
from graph_builder import build_knowledge_graph, get_graph_stats, merge_nodes # MERGE_NODES ADDED HERE
from semantic_search import run_semantic_search
# ... (visualize_graph function remains the same) ...

@st.cache_data(show_spinner=False)
def visualize_graph(G: nx.DiGraph, output_path: str = "graph_temp.html"):
    """
    Renders the NetworkX graph interactively using Pyvis and displays it in Streamlit.
    """
    if G.number_of_nodes() == 0:
        st.warning("Graph is empty. Run the NLP Pipeline first.")
        return

    try:
        # Use a consistent unique path for caching optimization
        file_path = f"temp_{output_path}"
        
        # Initialize Pyvis network
        net = Network(height="600px", width="100%", notebook=True, directed=True, bgcolor="#262730", font_color="#f0f2f6")
        net.toggle_physics(True)

        for node in G.nodes():
            # Customize node appearance
            size = G.degree(node) * 2 + 10 # Size based on node importance
            net.add_node(node, title=node, label=node, size=size, color="#4ecdc4")
        
        for u, v, data in G.edges(data=True):
            relation = data.get('relation', 'related')
            net.add_edge(u, v, title=relation, label=relation, color="#ffe66d", width=1.5)

        net.save_html(file_path)
        
        # Display the HTML file in Streamlit
        HtmlFile = open(file_path, 'r', encoding='utf-8')
        source_code = HtmlFile.read() 
        st.components.v1.html(source_code, height=620)
        HtmlFile.close()
        
    except Exception as e:
        st.error(f"Error during graph visualization: {e}")
        st.text("Could not render interactive graph. Displaying node list instead.")
        st.write("Nodes:", list(G.nodes)[:10])


# --- Streamlit Session State Initialization (CRITICAL for data persistence) ---
if 'raw_text' not in st.session_state:
    st.session_state['raw_text'] = ""
if 'extracted_data' not in st.session_state:
    st.session_state['extracted_data'] = pd.DataFrame()
if 'knowledge_graph' not in st.session_state:
    st.session_state['knowledge_graph'] = nx.DiGraph()
if 'pipeline_status' not in st.session_state:
    st.session_state['pipeline_status'] = "Idle"
if 'file_name' not in st.session_state:
    st.session_state['file_name'] = "No File"


# --- UI Layout and Tab Logic ---

st.set_page_config(layout="wide", page_title="AI-KnowMap Prototype")

st.sidebar.title("AI-KnowMap Navigation")
tab_names = ["🏠 Home", "📂 Upload Data", "🧠 NLP Pipeline", "🌐 Knowledge Graph", "🔍 Semantic Search", "🛠️ Admin Dashboard"]
current_tab = st.sidebar.radio("Go to:", tab_names)


# ... (Home, Upload Data, NLP Pipeline, Knowledge Graph, Semantic Search Tabs remain the same) ...
# I am only including the Admin Dashboard section for brevity in this response, 
# but you should copy this entire new file structure over your old app.py.


# ==============================================================================
# 🛠️ Admin Dashboard Tab (UPDATED)
# ==============================================================================
if current_tab == "🛠️ Admin Dashboard":
    st.title("🛠️ Admin Dashboard")
    G = st.session_state['knowledge_graph']
    stats = get_graph_stats(G)
    
    st.header("Pipeline Status & Logs")
    st.markdown(f"**Overall Pipeline Health:** :green[{st.session_state['pipeline_status']}]")
    st.markdown("---")

    st.header("Graph Statistics")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Nodes", stats['nodes'])
    col2.metric("Total Edges", stats['edges'])
    col3.metric("Top Entity", stats['top_entities'][0]['entity'] if stats['top_entities'] else 'N/A')
    
    st.subheader("Top 5 Connected Entities")
    if stats['top_entities']:
        top_df = pd.DataFrame(stats['top_entities'])
        st.dataframe(top_df, hide_index=True)

    st.header("Graph Refinement: Merge Nodes")

    if G.number_of_nodes() == 0:
        st.warning("Graph is empty. Build the graph first.")
    else:
        # Get list of all current nodes for selection
        node_list = sorted(list(G.nodes()))

        col_merge_1, col_merge_2 = st.columns(2)
        
        # User selects the node to be removed/merged FROM
        source_node = col_merge_1.selectbox(
            "Node to REMOVE (e.g., 'Google Inc.')", 
            options=node_list, 
            index=None,
            key="source_node_select"
        )
        
        # User selects the node to keep/merge INTO
        target_node = col_merge_2.selectbox(
            "Node to KEEP (e.g., 'Google')", 
            options=node_list,
            index=None,
            key="target_node_select"
        )

        if st.button("Execute Node Merge", type="primary"):
            if source_node and target_node and source_node != target_node:
                
                # --- CALL MERGE_NODES FUNCTION ---
                success = merge_nodes(G, source_node, target_node)
                
                if success:
                    st.session_state['pipeline_status'] = "Graph Refined"
                    st.success(f"Successfully merged '{source_node}' into '{target_node}'. Please check the Knowledge Graph tab.")
                    # Force a rerun to update stats immediately
                    st.rerun() 
                else:
                    st.error("Merge failed. Check if both nodes exist.")
            elif source_node == target_node and source_node is not None:
                 st.warning("Source and Target nodes must be different.")
            else:
                 st.error("Please select both a source and target node.")
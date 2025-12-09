import streamlit as st
import spacy
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import networkx as nx
import logging

# Set up logging for diagnostics
logging.basicConfig(level=logging.DEBUG, format='%(levelname)s: %(message)s')

@st.cache_resource
def load_semantic_model():
    """Loads the pre-trained Sentence Transformer model and the spaCy NLP model."""
    # Use a small, fast model for sentence embedding (good balance of speed and accuracy)
    model_name = 'all-MiniLM-L6-v2'
    try:
        # Load the sentence transformer model
        semantic_model = SentenceTransformer(model_name)
        # Load the small English spaCy model for robust sentence segmentation and context finding
        nlp_model = spacy.load("en_core_web_sm") 
        return semantic_model, nlp_model
    except Exception as e:
        logging.error(f"Failed to load NLP models: {e}")
        return None, None

def find_semantic_connections(texts, entities_to_map, model, nlp, threshold):
    """
    Finds semantic connections between selected entities based on cosine similarity
    of the surrounding text context.
    
    OPTIMIZATION: Only analyze sentences from documents that contain BOTH entities
    (Document-Level Co-occurrence).
    """
    G = nx.Graph()
    
    # 1. Prepare entities and graph nodes
    cleaned_entities = [entity.strip() for entity in entities_to_map if entity.strip()]
    
    for entity in cleaned_entities:
        G.add_node(entity)

    # Convert all text to a single list of strings for processing
    all_texts = [str(t) for t in texts]

    # 2. Iterate through all unique pairs of entities
    for i in range(len(cleaned_entities)):
        for j in range(i + 1, len(cleaned_entities)):
            entity_a = cleaned_entities[i]
            entity_b = cleaned_entities[j]
            
            logging.debug(f"Attempting to map: '{entity_a}' <-> '{entity_b}'")
            
            entity_a_lower = entity_a.lower()
            entity_b_lower = entity_b.lower()
            
            # --- Document-Level Co-occurrence Filtering ---
            # 3. Identify texts that contain BOTH entities (case-insensitive)
            co_occurring_texts = []
            for text in all_texts:
                text_lower = text.lower()
                if entity_a_lower in text_lower and entity_b_lower in text_lower:
                    co_occurring_texts.append(text)
            
            logging.debug(f"Found {len(co_occurring_texts)} co-occurring documents for {entity_a} <-> {entity_b}.")

            if not co_occurring_texts:
                 logging.debug(f"Skipping {entity_a} <-> {entity_b}. No documents contain both entities.")
                 continue
                 
            # 4. Collect context (sentences) ONLY from co-occurring texts
            context_a = []
            context_b = []
            
            for text in co_occurring_texts:
                try:
                    doc = nlp(text)
                    sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
                    
                    for sentence in sentences:
                        sentence_lower = sentence.lower()
                        # Context collection remains sentence-based, but is run on a tiny subset of documents
                        if entity_a_lower in sentence_lower:
                            context_a.append(sentence)
                        if entity_b_lower in sentence_lower:
                            context_b.append(sentence)
                except Exception as e:
                    logging.warning(f"Error processing co-occurring text with spaCy: {e}")
                    continue

            # 5. Check Context Sufficiency
            count_a = len(context_a)
            count_b = len(context_b)
            
            if count_a == 0 or count_b == 0:
                logging.debug(f"Skipping {entity_a} <-> {entity_b}. Documents found, but insufficient sentences isolated (E1: {count_a}, E2: {count_b})")
                continue 
            
            # 6. Calculate Semantic Similarity
            try:
                # Embeddings are calculated ONLY for the context sentences from the co-occurring documents.
                embeddings_a = model.encode(context_a, convert_to_tensor=True)
                embeddings_b = model.encode(context_b, convert_to_tensor=True)
            
                similarity_matrix = cosine_similarity(embeddings_a.cpu().numpy(), embeddings_b.cpu().numpy())
            
                if similarity_matrix.size > 0:
                    mean_similarity = similarity_matrix.mean()
                else:
                    mean_similarity = 0.0
            except Exception as e:
                logging.error(f"Error calculating similarity for {entity_a} <-> {entity_b}: {e}")
                mean_similarity = 0.0

            # 7. Apply Threshold and Add Edge
            if mean_similarity >= threshold:
                G.add_edge(entity_a, entity_b, 
                           similarity=mean_similarity,
                           weight=(mean_similarity - threshold) * 10) 

    return G
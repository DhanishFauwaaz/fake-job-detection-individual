import spacy
import pandas as pd
from typing import List, Tuple

# Load the required spaCy model once when the module is imported
try:
    # This must match the model you downloaded: en_core_web_sm
    nlp = spacy.load("en_core_web_sm") 
except OSError:
    print("SpaCy model 'en_core_web_sm' not found. Please run 'python -m spacy download en_core_web_sm'")
    nlp = None 

def extract_entities_relations(text: str) -> pd.DataFrame:
    """
    Performs Named Entity Recognition (NER) and extracts relationships (triples) from the text.

    Args:
        text (str): The cleaned text content.

    Returns:
        pd.DataFrame: A DataFrame containing (Entity_1, Relation, Entity_2) triples.
    """
    if not nlp or not text:
        return pd.DataFrame()

    doc = nlp(text)
    triples: List[Tuple[str, str, str]] = []

    # Simple logic using dependency parsing to find relations
    for sent in doc.sents:
        for token in sent:
            # Check for a verb that acts as the root (the relation)
            if token.dep_ == 'ROOT' and token.pos_ == 'VERB':
                # Find the subject (Entity 1)
                subject = [child for child in token.children if child.dep_ == 'nsubj']
                # Find the direct object (Entity 2)
                obj = [child for child in token.children if child.dep_ == 'dobj']

                if subject and obj:
                    entity_1 = subject[0].text
                    relation = token.text
                    entity_2 = obj[0].text
                    triples.append((entity_1, relation, entity_2))

    df = pd.DataFrame(triples, columns=['Entity_1', 'Relation', 'Entity_2'])
    return df
"""
GraphRAG Implementation for Electrochemical Data Analysis

This module implements a Graph Retrieval-Augmented Generation system
specifically designed for electrochemical and battery data analysis.
It combines knowledge graphs with large language models to enable
intelligent querying and analysis of scientific data.
"""

import pandas as pd
import numpy as np
import networkx as nx
from typing import Dict, List, Tuple, Optional, Any, Union
import sqlite3
import json
import logging
from dataclasses import dataclass, asdict
from abc import ABC, abstractmethod
import pickle
import hashlib
from pathlib import Path
import warnings

# Optional imports for enhanced functionality
try:
    import openai
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False
    warnings.warn("OpenAI not available. Some features will be limited.")

try:
    from sentence_transformers import SentenceTransformer
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False
    warnings.warn("SentenceTransformers not available. Using basic similarity.")

try:
    import faiss
    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False
    warnings.warn("FAISS not available. Using basic vector search.")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class Entity:
    """Represents an entity in the knowledge graph."""
    id: str
    name: str
    type: str
    properties: Dict[str, Any]
    embedding: Optional[np.ndarray] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert entity to dictionary representation."""
        result = asdict(self)
        if self.embedding is not None:
            result['embedding'] = self.embedding.tolist()
        return result
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Entity':
        """Create entity from dictionary representation."""
        if 'embedding' in data and data['embedding'] is not None:
            data['embedding'] = np.array(data['embedding'])
        return cls(**data)


@dataclass
class Relationship:
    """Represents a relationship between entities in the knowledge graph."""
    source_id: str
    target_id: str
    relation_type: str
    properties: Dict[str, Any]
    confidence: float = 1.0


@dataclass
class QueryResult:
    """Represents the result of a GraphRAG query."""
    query: str
    retrieved_entities: List[Entity]
    retrieved_relationships: List[Relationship]
    generated_response: str
    confidence_score: float
    reasoning: List[str]


class EmbeddingModel(ABC):
    """Abstract base class for embedding models."""
    
    @abstractmethod
    def encode(self, texts: List[str]) -> np.ndarray:
        """Encode texts into embeddings."""
        pass
    
    @abstractmethod
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings."""
        pass


class SentenceTransformerEmbedding(EmbeddingModel):
    """Sentence transformer based embedding model."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        if not HAS_SENTENCE_TRANSFORMERS:
            raise ImportError("SentenceTransformers is required for this embedding model")
        
        self.model = SentenceTransformer(model_name)
        
    def encode(self, texts: List[str]) -> np.ndarray:
        """Encode texts into embeddings."""
        return self.model.encode(texts, convert_to_numpy=True)
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings."""
        return self.model.get_sentence_embedding_dimension()


class BasicEmbedding(EmbeddingModel):
    """Basic TF-IDF based embedding model as fallback."""
    
    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vectorizer = TfidfVectorizer(max_features=384, stop_words='english')
        self.fitted = False
        
    def encode(self, texts: List[str]) -> np.ndarray:
        """Encode texts into embeddings."""
        if not self.fitted:
            self.vectorizer.fit(texts)
            self.fitted = True
        
        embeddings = self.vectorizer.transform(texts).toarray()
        return embeddings.astype(np.float32)
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings."""
        return 384


class VectorStore:
    """Vector store for efficient similarity search."""
    
    def __init__(self, embedding_model: EmbeddingModel):
        self.embedding_model = embedding_model
        self.entities: List[Entity] = []
        self.embeddings: Optional[np.ndarray] = None
        self.index = None
        
        if HAS_FAISS:
            self.use_faiss = True
        else:
            self.use_faiss = False
            
    def add_entities(self, entities: List[Entity]):
        """Add entities to the vector store."""
        self.entities.extend(entities)
        
        # Generate embeddings for entities without them
        texts_to_embed = []
        indices_to_update = []
        
        for i, entity in enumerate(self.entities):
            if entity.embedding is None:
                text = f"{entity.name} {entity.type} {' '.join(str(v) for v in entity.properties.values())}"
                texts_to_embed.append(text)
                indices_to_update.append(i)
        
        if texts_to_embed:
            new_embeddings = self.embedding_model.encode(texts_to_embed)
            
            for i, idx in enumerate(indices_to_update):
                self.entities[idx].embedding = new_embeddings[i]
        
        # Update the index
        self._build_index()
    
    def _build_index(self):
        """Build the search index."""
        if not self.entities:
            return
            
        embeddings = np.array([entity.embedding for entity in self.entities])
        self.embeddings = embeddings
        
        if self.use_faiss and len(embeddings) > 0:
            dimension = embeddings.shape[1]
            self.index = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity
            # Normalize embeddings for cosine similarity
            faiss.normalize_L2(embeddings)
            self.index.add(embeddings)
    
    def search(self, query: str, top_k: int = 10) -> List[Tuple[Entity, float]]:
        """Search for similar entities."""
        if not self.entities:
            return []
        
        query_embedding = self.embedding_model.encode([query])[0]
        
        if self.use_faiss and self.index is not None:
            query_embedding = query_embedding.reshape(1, -1)
            faiss.normalize_L2(query_embedding)
            
            scores, indices = self.index.search(query_embedding, min(top_k, len(self.entities)))
            
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx != -1:  # Valid index
                    results.append((self.entities[idx], float(score)))
            
            return results
        else:
            # Fallback to basic cosine similarity
            similarities = []
            for entity in self.entities:
                sim = np.dot(query_embedding, entity.embedding) / (
                    np.linalg.norm(query_embedding) * np.linalg.norm(entity.embedding)
                )
                similarities.append(sim)
            
            # Get top-k results
            top_indices = np.argsort(similarities)[::-1][:top_k]
            
            return [(self.entities[idx], similarities[idx]) for idx in top_indices]


class KnowledgeGraph:
    """Knowledge graph for storing entities and relationships."""
    
    def __init__(self):
        self.graph = nx.MultiDiGraph()
        self.entities: Dict[str, Entity] = {}
        self.relationships: List[Relationship] = []
    
    def add_entity(self, entity: Entity):
        """Add an entity to the knowledge graph."""
        self.entities[entity.id] = entity
        self.graph.add_node(entity.id, **entity.properties)
    
    def add_relationship(self, relationship: Relationship):
        """Add a relationship to the knowledge graph."""
        self.relationships.append(relationship)
        self.graph.add_edge(
            relationship.source_id,
            relationship.target_id,
            relation_type=relationship.relation_type,
            **relationship.properties
        )
    
    def get_neighbors(self, entity_id: str, relation_types: Optional[List[str]] = None) -> List[Entity]:
        """Get neighboring entities."""
        neighbors = []
        
        if entity_id not in self.graph:
            return neighbors
        
        for neighbor_id in self.graph.neighbors(entity_id):
            edge_data = self.graph.get_edge_data(entity_id, neighbor_id)
            
            if relation_types is None:
                neighbors.append(self.entities[neighbor_id])
            else:
                for edge in edge_data.values():
                    if edge.get('relation_type') in relation_types:
                        neighbors.append(self.entities[neighbor_id])
                        break
        
        return neighbors
    
    def get_subgraph(self, entity_ids: List[str], depth: int = 1) -> 'KnowledgeGraph':
        """Extract a subgraph around given entities."""
        subgraph_kg = KnowledgeGraph()
        
        # BFS to find entities within specified depth
        visited = set()
        queue = [(entity_id, 0) for entity_id in entity_ids]
        
        while queue:
            current_id, current_depth = queue.pop(0)
            
            if current_id in visited or current_depth > depth:
                continue
                
            visited.add(current_id)
            
            if current_id in self.entities:
                subgraph_kg.add_entity(self.entities[current_id])
                
                # Add neighbors if within depth limit
                if current_depth < depth:
                    for neighbor_id in self.graph.neighbors(current_id):
                        if neighbor_id not in visited:
                            queue.append((neighbor_id, current_depth + 1))
        
        # Add relationships between entities in the subgraph
        for relationship in self.relationships:
            if (relationship.source_id in visited and 
                relationship.target_id in visited):
                subgraph_kg.add_relationship(relationship)
        
        return subgraph_kg
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert knowledge graph to dictionary representation."""
        return {
            'entities': {eid: entity.to_dict() for eid, entity in self.entities.items()},
            'relationships': [asdict(rel) for rel in self.relationships]
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'KnowledgeGraph':
        """Create knowledge graph from dictionary representation."""
        kg = cls()
        
        # Load entities
        for entity_data in data['entities'].values():
            entity = Entity.from_dict(entity_data)
            kg.add_entity(entity)
        
        # Load relationships
        for rel_data in data['relationships']:
            relationship = Relationship(**rel_data)
            kg.add_relationship(relationship)
        
        return kg


class ElectrochemicalDataProcessor:
    """Processor for electrochemical data to build knowledge graphs."""
    
    def __init__(self):
        self.property_mapping = {
            'Voltage': 'electrical_property',
            'Capacity': 'energy_storage_property',
            'Conductivity': 'electrical_property',
            'Current': 'electrical_property',
            'Resistance': 'electrical_property',
            'Energy': 'energy_property',
            'Power': 'energy_property'
        }
    
    def process_dataframe(self, df: pd.DataFrame) -> KnowledgeGraph:
        """Process electrochemical data DataFrame into a knowledge graph."""
        kg = KnowledgeGraph()
        
        logger.info(f"Processing {len(df)} data records...")
        
        # Create material entities
        materials = df['Name'].unique()
        for material in materials:
            if pd.isna(material):
                continue
                
            entity_id = f"material_{hashlib.md5(str(material).encode()).hexdigest()[:8]}"
            
            # Get material properties
            material_data = df[df['Name'] == material]
            properties = {
                'name': material,
                'properties_count': len(material_data),
                'doi_count': material_data['DOI'].nunique() if 'DOI' in material_data.columns else 0
            }
            
            # Add property statistics
            for prop in material_data['Property'].unique():
                if pd.isna(prop):
                    continue
                prop_data = material_data[material_data['Property'] == prop]
                properties[f"{prop.lower()}_count"] = len(prop_data)
                
                if 'Value' in prop_data.columns:
                    values = pd.to_numeric(prop_data['Value'], errors='coerce').dropna()
                    if len(values) > 0:
                        properties[f"{prop.lower()}_mean"] = float(values.mean())
                        properties[f"{prop.lower()}_std"] = float(values.std())
                        properties[f"{prop.lower()}_min"] = float(values.min())
                        properties[f"{prop.lower()}_max"] = float(values.max())
            
            entity = Entity(
                id=entity_id,
                name=material,
                type='material',
                properties=properties
            )
            kg.add_entity(entity)
        
        # Create property entities and relationships
        for _, row in df.iterrows():
            if pd.isna(row['Name']) or pd.isna(row['Property']):
                continue
                
            material_id = f"material_{hashlib.md5(str(row['Name']).encode()).hexdigest()[:8]}"
            
            # Create property entity
            property_id = f"prop_{hashlib.md5(f"{row['Property']}_{row['Name']}_{row.get('Value', '')}".encode()).hexdigest()[:8]}"
            
            property_type = self.property_mapping.get(row['Property'], 'general_property')
            
            prop_properties = {
                'property_type': row['Property'],
                'value': row.get('Value', None),
                'unit': row.get('Unit', None),
                'raw_value': row.get('Raw_value', None),
                'raw_unit': row.get('Raw_unit', None)
            }
            
            # Add additional metadata if available
            for col in ['DOI', 'Title', 'Journal', 'Date', 'Correctness', 'Tag']:
                if col in row and not pd.isna(row[col]):
                    prop_properties[col.lower()] = row[col]
            
            property_entity = Entity(
                id=property_id,
                name=f"{row['Property']} of {row['Name']}",
                type=property_type,
                properties=prop_properties
            )
            kg.add_entity(property_entity)
            
            # Create relationship between material and property
            relationship = Relationship(
                source_id=material_id,
                target_id=property_id,
                relation_type='has_property',
                properties={
                    'measurement_context': row.get('Specifier', ''),
                    'confidence': 1.0 if row.get('Correctness') == 'correct' else 0.8
                }
            )
            kg.add_relationship(relationship)
        
        # Create relationships between materials with similar properties
        self._create_similarity_relationships(kg)
        
        logger.info(f"Created knowledge graph with {len(kg.entities)} entities and {len(kg.relationships)} relationships")
        
        return kg
    
    def _create_similarity_relationships(self, kg: KnowledgeGraph):
        """Create similarity relationships between materials."""
        material_entities = [e for e in kg.entities.values() if e.type == 'material']
        
        for i, mat1 in enumerate(material_entities):
            for mat2 in material_entities[i+1:]:
                similarity_score = self._calculate_material_similarity(mat1, mat2)
                
                if similarity_score > 0.7:  # Threshold for similarity
                    relationship = Relationship(
                        source_id=mat1.id,
                        target_id=mat2.id,
                        relation_type='similar_to',
                        properties={'similarity_score': similarity_score}
                    )
                    kg.add_relationship(relationship)
    
    def _calculate_material_similarity(self, mat1: Entity, mat2: Entity) -> float:
        """Calculate similarity between two materials based on their properties."""
        props1 = set(k for k in mat1.properties.keys() if k.endswith('_count') and mat1.properties[k] > 0)
        props2 = set(k for k in mat2.properties.keys() if k.endswith('_count') and mat2.properties[k] > 0)
        
        if not props1 or not props2:
            return 0.0
        
        intersection = len(props1.intersection(props2))
        union = len(props1.union(props2))
        
        return intersection / union if union > 0 else 0.0


class LLMInterface(ABC):
    """Abstract interface for language models."""
    
    @abstractmethod
    def generate_response(self, prompt: str, context: str) -> str:
        """Generate a response given a prompt and context."""
        pass


class OpenAIInterface(LLMInterface):
    """OpenAI GPT interface."""
    
    def __init__(self, api_key: str, model: str = "gpt-3.5-turbo"):
        if not HAS_OPENAI:
            raise ImportError("OpenAI library is required for this interface")
        
        openai.api_key = api_key
        self.model = model
    
    def generate_response(self, prompt: str, context: str) -> str:
        """Generate a response using OpenAI API."""
        messages = [
            {"role": "system", "content": "You are an expert in electrochemical and battery research. Use the provided context to answer questions accurately and provide insights."},
            {"role": "user", "content": f"Context: {context}\n\nQuestion: {prompt}"}
        ]
        
        try:
            response = openai.ChatCompletion.create(
                model=self.model,
                messages=messages,
                temperature=0.7,
                max_tokens=1000
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return "I apologize, but I encountered an error while generating a response."


class MockLLMInterface(LLMInterface):
    """Mock LLM interface for testing and fallback."""
    
    def generate_response(self, prompt: str, context: str) -> str:
        """Generate a simple template-based response."""
        return f"""Based on the available electrochemical data context, I can provide the following insights regarding your query: "{prompt}"

Key findings from the data:
{context[:500]}...

This analysis is based on the knowledge graph constructed from electrochemical research data. For more detailed analysis, please configure a proper LLM interface."""


class GraphRAG:
    """Main GraphRAG implementation for electrochemical data analysis."""
    
    def __init__(self, 
                 embedding_model: Optional[EmbeddingModel] = None,
                 llm_interface: Optional[LLMInterface] = None,
                 data_processor: Optional[ElectrochemicalDataProcessor] = None):
        
        # Initialize components
        if embedding_model is None:
            if HAS_SENTENCE_TRANSFORMERS:
                self.embedding_model = SentenceTransformerEmbedding()
            else:
                self.embedding_model = BasicEmbedding()
        else:
            self.embedding_model = embedding_model
        
        self.llm_interface = llm_interface or MockLLMInterface()
        self.data_processor = data_processor or ElectrochemicalDataProcessor()
        
        # Initialize storage components
        self.knowledge_graph = KnowledgeGraph()
        self.vector_store = VectorStore(self.embedding_model)
        
        logger.info("GraphRAG system initialized")
    
    def load_data(self, data_source: Union[str, pd.DataFrame]):
        """Load data from various sources."""
        if isinstance(data_source, str):
            if data_source.endswith('.csv'):
                df = pd.read_csv(data_source)
            elif data_source.endswith('.db'):
                conn = sqlite3.connect(data_source)
                df = pd.read_sql_query("SELECT * FROM battery_data", conn)
                conn.close()
            else:
                raise ValueError(f"Unsupported file format: {data_source}")
        elif isinstance(data_source, pd.DataFrame):
            df = data_source
        else:
            raise ValueError("Data source must be a file path or pandas DataFrame")
        
        logger.info(f"Loading data with {len(df)} records...")
        
        # Process data into knowledge graph
        self.knowledge_graph = self.data_processor.process_dataframe(df)
        
        # Add entities to vector store
        entities = list(self.knowledge_graph.entities.values())
        self.vector_store.add_entities(entities)
        
        logger.info("Data loading complete")
    
    def query(self, 
              query_text: str, 
              top_k: int = 10, 
              subgraph_depth: int = 1,
              min_similarity: float = 0.1) -> QueryResult:
        """Execute a GraphRAG query."""
        
        logger.info(f"Processing query: {query_text}")
        
        # Step 1: Retrieve relevant entities using vector search
        search_results = self.vector_store.search(query_text, top_k=top_k)
        
        # Filter by minimum similarity
        relevant_entities = [
            entity for entity, score in search_results 
            if score >= min_similarity
        ]
        
        if not relevant_entities:
            logger.warning("No relevant entities found")
            return QueryResult(
                query=query_text,
                retrieved_entities=[],
                retrieved_relationships=[],
                generated_response="I couldn't find any relevant information for your query.",
                confidence_score=0.0,
                reasoning=["No relevant entities found in the knowledge graph"]
            )
        
        # Step 2: Expand to subgraph
        entity_ids = [entity.id for entity in relevant_entities]
        subgraph = self.knowledge_graph.get_subgraph(entity_ids, depth=subgraph_depth)
        
        # Step 3: Prepare context for LLM
        context = self._prepare_context(subgraph, query_text)
        
        # Step 4: Generate response using LLM
        response = self.llm_interface.generate_response(query_text, context)
        
        # Step 5: Calculate confidence score
        confidence_score = self._calculate_confidence(search_results, len(subgraph.entities))
        
        # Step 6: Generate reasoning
        reasoning = self._generate_reasoning(relevant_entities, subgraph, search_results)
        
        return QueryResult(
            query=query_text,
            retrieved_entities=list(subgraph.entities.values()),
            retrieved_relationships=subgraph.relationships,
            generated_response=response,
            confidence_score=confidence_score,
            reasoning=reasoning
        )
    
    def _prepare_context(self, subgraph: KnowledgeGraph, query: str) -> str:
        """Prepare context string for LLM."""
        context_parts = []
        
        # Add entity information
        context_parts.append("=== RELEVANT MATERIALS AND PROPERTIES ===")
        
        materials = [e for e in subgraph.entities.values() if e.type == 'material']
        properties = [e for e in subgraph.entities.values() if e.type != 'material']
        
        for material in materials[:5]:  # Limit to top 5 materials
            context_parts.append(f"\nMaterial: {material.name}")
            context_parts.append(f"Properties: {material.properties}")
            
            # Add related properties
            related_props = [
                prop for prop in properties 
                if any(rel.source_id == material.id and rel.target_id == prop.id 
                       for rel in subgraph.relationships)
            ]
            
            if related_props:
                context_parts.append("Measured properties:")
                for prop in related_props[:3]:  # Limit to top 3 properties
                    context_parts.append(f"  - {prop.name}: {prop.properties}")
        
        # Add relationship information
        if subgraph.relationships:
            context_parts.append("\n=== RELATIONSHIPS ===")
            for rel in subgraph.relationships[:10]:  # Limit to top 10 relationships
                source_name = subgraph.entities[rel.source_id].name
                target_name = subgraph.entities[rel.target_id].name
                context_parts.append(f"{source_name} --{rel.relation_type}--> {target_name}")
        
        return "\n".join(context_parts)
    
    def _calculate_confidence(self, search_results: List[Tuple[Entity, float]], subgraph_size: int) -> float:
        """Calculate confidence score for the query result."""
        if not search_results:
            return 0.0
        
        # Average similarity score
        avg_similarity = np.mean([score for _, score in search_results])
        
        # Boost confidence with more entities in subgraph
        size_factor = min(1.0, subgraph_size / 10)
        
        return float(avg_similarity * 0.7 + size_factor * 0.3)
    
    def _generate_reasoning(self, 
                          entities: List[Entity], 
                          subgraph: KnowledgeGraph,
                          search_results: List[Tuple[Entity, float]]) -> List[str]:
        """Generate reasoning steps for the query result."""
        reasoning = []
        
        reasoning.append(f"Found {len(entities)} relevant entities through vector similarity search")
        
        if search_results:
            best_match = search_results[0]
            reasoning.append(f"Best match: '{best_match[0].name}' (similarity: {best_match[1]:.3f})")
        
        reasoning.append(f"Expanded to subgraph with {len(subgraph.entities)} entities and {len(subgraph.relationships)} relationships")
        
        material_count = len([e for e in subgraph.entities.values() if e.type == 'material'])
        property_count = len(subgraph.entities) - material_count
        
        reasoning.append(f"Analysis includes {material_count} materials and {property_count} properties")
        
        return reasoning
    
    def save_knowledge_graph(self, filepath: str):
        """Save the knowledge graph to a file."""
        data = {
            'knowledge_graph': self.knowledge_graph.to_dict(),
            'metadata': {
                'entity_count': len(self.knowledge_graph.entities),
                'relationship_count': len(self.knowledge_graph.relationships),
                'embedding_dimension': self.embedding_model.get_embedding_dimension()
            }
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2, default=str)
        
        logger.info(f"Knowledge graph saved to {filepath}")
    
    def load_knowledge_graph(self, filepath: str):
        """Load a knowledge graph from a file."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        self.knowledge_graph = KnowledgeGraph.from_dict(data['knowledge_graph'])
        
        # Rebuild vector store
        entities = list(self.knowledge_graph.entities.values())
        self.vector_store = VectorStore(self.embedding_model)
        self.vector_store.add_entities(entities)
        
        logger.info(f"Knowledge graph loaded from {filepath}")
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about the knowledge graph."""
        return {
            'total_entities': len(self.knowledge_graph.entities),
            'total_relationships': len(self.knowledge_graph.relationships),
            'entity_types': {
                entity_type: len([e for e in self.knowledge_graph.entities.values() if e.type == entity_type])
                for entity_type in set(e.type for e in self.knowledge_graph.entities.values())
            },
            'relationship_types': {
                rel_type: len([r for r in self.knowledge_graph.relationships if r.relation_type == rel_type])
                for rel_type in set(r.relation_type for r in self.knowledge_graph.relationships)
            }
        }


# Example usage and utility functions
def create_graphrag_system(data_path: str, 
                         openai_api_key: Optional[str] = None) -> GraphRAG:
    """Create a complete GraphRAG system for electrochemical data."""
    
    # Initialize LLM interface
    if openai_api_key and HAS_OPENAI:
        llm_interface = OpenAIInterface(openai_api_key)
        logger.info("Using OpenAI GPT interface")
    else:
        llm_interface = MockLLMInterface()
        logger.info("Using mock LLM interface")
    
    # Create GraphRAG system
    graph_rag = GraphRAG(llm_interface=llm_interface)
    
    # Load data
    graph_rag.load_data(data_path)
    
    return graph_rag


def demo_queries() -> List[str]:
    """Get a list of demo queries for testing."""
    return [
        "What materials have the highest capacity?",
        "Tell me about lithium-based battery materials",
        "What is the relationship between voltage and capacity?",
        "Which materials are most conductive?",
        "Show me materials with similar properties to LiCoO2",
        "What are the typical voltage ranges for different battery chemistries?",
        "How does temperature affect battery performance?",
        "What materials are used in sodium-ion batteries?",
        "Compare the energy density of different electrode materials",
        "What factors influence battery cycle life?"
    ]


if __name__ == "__main__":
    # Example usage
    import argparse
    
    parser = argparse.ArgumentParser(description="GraphRAG for Electrochemical Data")
    parser.add_argument("--data", type=str, default="echem_data/battery-2022-merged.csv",
                       help="Path to data file")
    parser.add_argument("--query", type=str, 
                       help="Query to execute")
    parser.add_argument("--save-kg", type=str,
                       help="Path to save knowledge graph")
    parser.add_argument("--load-kg", type=str,
                       help="Path to load knowledge graph")
    parser.add_argument("--demo", action="store_true",
                       help="Run demo queries")
    
    args = parser.parse_args()
    
    # Create GraphRAG system
    graph_rag = GraphRAG()
    
    if args.load_kg:
        graph_rag.load_knowledge_graph(args.load_kg)
    else:
        if Path(args.data).exists():
            graph_rag.load_data(args.data)
        else:
            logger.error(f"Data file not found: {args.data}")
            exit(1)
    
    if args.save_kg:
        graph_rag.save_knowledge_graph(args.save_kg)
    
    # Print statistics
    stats = graph_rag.get_statistics()
    print("\n=== Knowledge Graph Statistics ===")
    for key, value in stats.items():
        print(f"{key}: {value}")
    
    # Execute query or demo
    if args.query:
        result = graph_rag.query(args.query)
        print(f"\n=== Query Result ===")
        print(f"Query: {result.query}")
        print(f"Confidence: {result.confidence_score:.3f}")
        print(f"Response: {result.generated_response}")
        print(f"Retrieved {len(result.retrieved_entities)} entities")
    elif args.demo:
        print("\n=== Demo Queries ===")
        for query in demo_queries()[:3]:  # Run first 3 demo queries
            print(f"\nQuery: {query}")
            result = graph_rag.query(query)
            print(f"Confidence: {result.confidence_score:.3f}")
            print(f"Response: {result.generated_response[:200]}...")
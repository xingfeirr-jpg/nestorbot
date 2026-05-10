import os
import json
from typing import List, Dict, Any, Optional
from neo4j import GraphDatabase, Driver
from loguru import logger
from dotenv import load_dotenv
from .types import Theme, Semantic, Episode

load_dotenv()


class GraphStore:
    """
    Neo4j adapter for xMemory.
    Handles low-level graph operations and schema management.
    """

    def __init__(
        self,
        uri: str = "bolt://localhost:7687",
        user: str = "neo4j",
        password: str | None = None,
    ):
        if password is None:
            password = os.getenv("NEO4J_PSWD")

        if password is None:
            raise ValueError(
                "Neo4j password is required. Please set NEO4J_PSWD environment variable "
                "or create a .env file with NEO4J_PSWD=your_password"
            )

        self.uri = uri
        self.auth = (user, password)
        self.driver: Optional[Driver] = None
        self._connect()

    def _connect(self):
        try:
            self.driver = GraphDatabase.driver(self.uri, auth=self.auth)
            self.driver.verify_connectivity()
            logger.info(f"Connected to Neo4j at {self.uri}")
        except Exception as e:
            logger.error(f"Failed to connect to Neo4j: {e}")
            raise

    def close(self):
        if self.driver:
            self.driver.close()

    def execute_cypher(
        self, query: str, parameters: Dict[str, Any] = None
    ) -> List[Dict[str, Any]]:
        """Execute a Cypher query and return results as a list of dictionaries."""
        if not self.driver:
            self._connect()

        # Explicitly use neo4j database to avoid ambiguity
        with self.driver.session(database="neo4j") as session:
            result = session.run(query, parameters or {})
            return [record.data() for record in result]

    def initialize_schema(self):
        """Initialize indices and constraints."""
        import os as _os

        logger.info("Initializing Neo4j schema...")

        # Read dimensions from config, default to 1536
        dimensions = int(_os.environ.get("NEO4J_VECTOR_DIMENSION", "1536"))
        logger.info(f"Using vector dimensions: {dimensions}")

        # Vector indices
        self._create_vector_index("theme_embedding_index", "Theme", "embedding", dimensions)
        self._create_vector_index(
            "semantic_embedding_index", "Semantic", "embedding", dimensions
        )
        self._create_vector_index(
            "episode_embedding_index", "Episode", "embedding", dimensions
        )

        # Constraints
        queries = [
            "CREATE CONSTRAINT theme_id IF NOT EXISTS FOR (t:Theme) REQUIRE t.id IS UNIQUE",
            "CREATE CONSTRAINT semantic_id IF NOT EXISTS FOR (s:Semantic) REQUIRE s.id IS UNIQUE",
            "CREATE CONSTRAINT episode_id IF NOT EXISTS FOR (e:Episode) REQUIRE e.id IS UNIQUE",
        ]

        for q in queries:
            try:
                self.execute_cypher(q)
            except Exception as e:
                logger.warning(f"Constraint init warning: {e}")

    def drop_index(self, index_name: str):
        query = f"DROP INDEX {index_name} IF EXISTS"
        try:
            self.execute_cypher(query)
            logger.info(f"Dropped index: {index_name}")
        except Exception as e:
            logger.warning(f"Failed to drop index {index_name}: {e}")

    def _create_vector_index(
        self, index_name: str, label: str, property: str, dimensions: int
    ):
        """Helper to create vector index if not exists, or recreate if dimensions changed."""
        try:
            check_query = "SHOW INDEXES WHERE name = $name"
            exists = self.execute_cypher(check_query, {"name": index_name})

            if not exists:
                query = (
                    f"CREATE VECTOR INDEX {index_name} IF NOT EXISTS "
                    f"FOR (n:{label}) ON (n.{property}) "
                    f"OPTIONS {{indexConfig: {{ `vector.dimensions`: {dimensions}, `vector.similarity_function`: 'cosine' }}}}"
                )
                self.execute_cypher(query)
                logger.info(f"Created vector index: {index_name}")
            else:
                existing_dims = exists[0].get("options", {}).get("indexConfig", {}).get("vector", {}).get("dimensions") if exists else None
                if existing_dims and existing_dims != dimensions:
                    logger.warning(f"Index {index_name} has {existing_dims} dims, expected {dimensions}. Dropping and recreating...")
                    self.drop_index(index_name)
                    query = (
                        f"CREATE VECTOR INDEX {index_name} "
                        f"FOR (n:{label}) ON (n.{property}) "
                        f"OPTIONS {{indexConfig: {{ `vector.dimensions`: {dimensions}, `vector.similarity_function`: 'cosine' }}}}"
                    )
                    self.execute_cypher(query)
                    logger.info(f"Recreated vector index: {index_name} with {dimensions} dims")
                else:
                    logger.info(f"Index {index_name} already exists with correct dimensions.")

        except Exception as e:
            logger.error(f"Failed to create vector index {index_name}: {e}")
            raise

    # --- Node Operations ---

    def add_theme(self, theme: Theme):
        query = """
        MERGE (t:Theme {id: $id})
        SET t.title = $title,
            t.embedding = $embedding,
            t.metadata = $metadata
        """
        self.execute_cypher(
            query,
            {
                "id": theme.id,
                "title": theme.title,
                "embedding": theme.embedding,
                "metadata": json.dumps(theme.metadata),
            },
        )

    def add_semantic(self, semantic: Semantic):
        query = """
        MERGE (s:Semantic {id: $id})
        SET s.content = $content,
            s.embedding = $embedding,
            s.metadata = $metadata
        """
        self.execute_cypher(
            query,
            {
                "id": semantic.id,
                "content": semantic.content,
                "embedding": semantic.embedding,
                "metadata": json.dumps(semantic.metadata),
            },
        )

        # Link to Episode
        self.execute_cypher(
            """
            MATCH (s:Semantic {id: $sid})
            MERGE (e:Episode {id: $eid})
            MERGE (s)-[:DERIVED_FROM]->(e)
        """,
            {"sid": semantic.id, "eid": semantic.episode_id},
        )

        # Link to Theme
        if semantic.theme_id:
            self.execute_cypher(
                """
                MATCH (s:Semantic {id: $sid})
                MERGE (t:Theme {id: $tid})
                MERGE (t)-[:CONTAINS]->(s)
            """,
                {"sid": semantic.id, "tid": semantic.theme_id},
            )

    def add_episode(self, episode: Episode):
        # Serialize messages to JSON for storage
        messages_json = json.dumps(
            [
                {
                    "role": m.role,
                    "content": m.content,
                    "timestamp": m.timestamp,
                }
                for m in episode.messages
            ]
        )

        query = """
        MERGE (e:Episode {id: $id})
        SET e.summary = $summary,
            e.timestamp = $timestamp,
            e.embedding = $embedding,
            e.metadata = $metadata,
            e.messages = $messages
        """
        self.execute_cypher(
            query,
            {
                "id": episode.id,
                "summary": episode.summary,
                "timestamp": episode.timestamp,
                "embedding": episode.embedding or [],
                "metadata": json.dumps(episode.metadata),
                "messages": messages_json,
            },
        )

    def update_similarity_edge(
        self, source_id: str, target_id: str, label: str, score: float
    ):
        """Update SIMILAR_TO edge between nodes."""
        query = f"""
        MATCH (a:{label} {{id: $sid}})
        MATCH (b:{label} {{id: $tid}})
        MERGE (a)-[r:SIMILAR_TO]-(b)
        SET r.score = $score
        """
        self.execute_cypher(query, {"sid": source_id, "tid": target_id, "score": score})

    def get_all_themes_embeddings(self) -> List[Dict[str, Any]]:
        """id, embedding"""
        return self.execute_cypher(
            "MATCH (t:Theme) RETURN t.id as id, t.embedding as embedding"
        )

    def get_semantics_in_theme(self, theme_id: str) -> List[Dict[str, Any]]:
        return self.execute_cypher(
            """
            MATCH (t:Theme {id: $tid})-[:CONTAINS]->(s:Semantic) 
            RETURN s.id as id, s.embedding as embedding, s.content as content
        """,
            {"tid": theme_id},
        )

    def update_theme_embedding(self, theme_id: str, embedding: List[float]):
        """Update Theme centroid embedding. Called after Semantics are added/removed."""
        self.execute_cypher(
            "MATCH (t:Theme {id: $tid}) SET t.embedding = $embedding",
            {"tid": theme_id, "embedding": embedding},
        )

    def reassign_semantic_to_theme(
        self, semantic_id: str, old_theme_id: str, new_theme_id: str
    ):
        """Move a Semantic node from one Theme to another."""
        # Delete old CONTAINS edge
        self.execute_cypher(
            """
            MATCH (t:Theme {id: $old_tid})-[r:CONTAINS]->(s:Semantic {id: $sid})
            DELETE r
            """,
            {"old_tid": old_theme_id, "sid": semantic_id},
        )
        # Create new CONTAINS edge
        self.execute_cypher(
            """
            MATCH (t:Theme {id: $new_tid}), (s:Semantic {id: $sid})
            MERGE (t)-[:CONTAINS]->(s)
            """,
            {"new_tid": new_theme_id, "sid": semantic_id},
        )

    def delete_theme(self, theme_id: str):
        """Delete a Theme node and all its relationships."""
        self.execute_cypher(
            "MATCH (t:Theme {id: $tid}) DETACH DELETE t",
            {"tid": theme_id},
        )

    def clear_database(self):
        """Dangerous: Clears all data."""
        self.execute_cypher("MATCH (n) DETACH DELETE n")

    def get_episode_messages(self, episode_id: str) -> List[Dict[str, Any]]:
        """
        Retrieve original messages for an episode.
        Messages are stored as JSON in episode.messages property.
        """
        result = self.execute_cypher(
            "MATCH (e:Episode {id: $eid}) RETURN e.messages as messages",
            {"eid": episode_id},
        )
        if result and result[0].get("messages"):
            try:
                messages = json.loads(result[0]["messages"])
                return messages
            except Exception as e:
                logger.warning(f"Failed to parse episode messages: {e}")
                return []
        return []

    def find_nearest_nodes(
        self, label: str, embedding: List[float], k: int = 5
    ) -> List[Dict[str, Any]]:
        """Find nearest nodes using vector index. Returns props and score."""
        index_name = (
            "theme_embedding_index"
            if label == "Theme"
            else "semantic_embedding_index"
            if label == "Semantic"
            else "episode_embedding_index"
        )

        query = f"""
        CALL db.index.vector.queryNodes($index_name, $k, $embedding)
        YIELD node, score
        RETURN properties(node) as props, score
        """
        return self.execute_cypher(
            query, {"index_name": index_name, "k": k, "embedding": embedding}
        )

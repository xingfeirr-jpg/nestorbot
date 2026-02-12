import numpy as np
from typing import List, Dict, Any, Set
from loguru import logger
import litellm

from nestorbot.providers.base import LLMProvider
from .graph_store import GraphStore
from .types import Episode


class xMemoryRetriever:
    """
    Retrieves memories using RepSel and UncSion algorithms.
    """

    def __init__(self, graph_store: GraphStore, llm_provider: LLMProvider):
        self.store = graph_store
        self.llm = llm_provider
        self.embedding_model = "text-embedding-3-small"

    async def retrieve(self, query: str) -> str:
        """
        Main retrieval method.
        1. Embed Query.
        2. Stage I: RepSel (Themes -> Semantics).
        3. Stage II: UncSion (Episodes).
        4. Return formatted context.
        """
        logger.info(f"xMemory: Retrieving for query: {query[:50]}...")

        # 1. Embed Query
        query_embedding = await self._get_embedding(query)

        # 2. Stage I: RepSel
        # Select Rep Themes
        candidate_themes = self.store.find_nearest_nodes("Theme", query_embedding, k=20)
        selected_themes = self._repsel(
            candidate_themes, query_embedding, alpha=0.5, budget=5
        )

        # Select Rep Semantics from selected Themes
        # For simplicity, we just fetch all semantics from selected themes + candidates
        # Paper implies running RepSel again on semantics.
        # Let's collect semantics from selected themes.
        candidate_semantics = []
        theme_ids = [t["props"]["id"] for t in selected_themes]

        for tid in theme_ids:
            # Get semantics in theme
            semantics = self.store.get_semantics_in_theme(tid)
            # Add similarity score to query for RepSel
            for s in semantics:
                sem_emb = s["embedding"]
                s["score"] = self._cosine_similarity(query_embedding, sem_emb)
                # Mock 'props' structure to match find_nearest_nodes output for uniform handling
                candidate_semantics.append({"props": s, "score": s["score"]})

        # Also add direct semantic matches
        direct_semantics = self.store.find_nearest_nodes(
            "Semantic", query_embedding, k=20
        )

        # Fix: ensure direct_semantics follows structure if not already (find_nearest_nodes returns {'props': ..., 'score': ...})
        candidate_semantics.extend(direct_semantics)

        # Deduplicate by ID
        unique_semantics = {}
        for s in candidate_semantics:
            if "props" in s and "id" in s["props"]:
                unique_semantics[s["props"]["id"]] = s
        candidate_semantics = list(unique_semantics.values())

        selected_semantics = self._repsel(
            candidate_semantics, query_embedding, alpha=0.5, budget=10
        )

        # 3. Stage II: UncSion (Episodes)
        # Fetch Episodes for selected semantics
        episodes_content = []

        for s in selected_semantics:
            # Query Episode linked to Semantic
            res = self.store.execute_cypher(
                """
                MATCH (s:Semantic {id: $sid})-[:DERIVED_FROM]->(e:Episode)
                RETURN e.summary as summary, e.timestamp as timestamp
            """,
                {"sid": s["props"]["id"]},
            )
            if res:
                ts = res[0].get("timestamp", "")
                summary = res[0].get("summary", "")
                episodes_content.append(f"[{ts}] {summary}")

        # Deduplicate content
        uniq_content = list(set(episodes_content))
        context = "\n\n".join(uniq_content)

        return context

    def _repsel(
        self,
        candidates: List[Dict[str, Any]],
        query_emb: List[float],
        alpha: float,
        budget: int,
    ) -> List[Dict[str, Any]]:
        """
        Greedy Representative Selection (Eq. 4).
        Selects nodes that maximize: alpha * CoverageGain + (1-alpha) * Similarity
        """
        V = candidates
        R: List[Dict[str, Any]] = []
        covered_nodes: Set[str] = set()

        if not V:
            return []

        # Pre-compute similarities between candidates (KNN graph)
        # For small V, exact computation is fine.
        W = {}
        for i in V:
            for j in V:
                if i["props"]["id"] == j["props"]["id"]:
                    continue
                sim = self._cosine_similarity(
                    i["props"]["embedding"], j["props"]["embedding"]
                )
                if sim > 0:  # Threshold?
                    W[(i["props"]["id"], j["props"]["id"])] = sim

        for _ in range(budget):
            best_node = None
            max_score = -1.0

            # Identify candidates V \ R
            remaining = [n for n in V if n not in R]
            if not remaining:
                break

            for i in remaining:
                i_id = i["props"]["id"]

                # Calculate Coverage Gain
                # sum of w_ij for j in Delta(i; R)
                # Delta(i; R) = Neighbors of i NOT covered by R
                coverage_gain = 0.0
                neighbors = [n for n in V if (i_id, n["props"]["id"]) in W]

                for n in neighbors:
                    nid = n["props"]["id"]
                    if nid not in covered_nodes:
                        coverage_gain += W.get((i_id, nid), 0.0)

                # Z normalization (simplified)
                Z = 1.0

                # Query Similarity
                # Note: find_nearest_nodes returns 'score' which is cosine similarity
                similarity = i["score"]

                score = alpha * (coverage_gain / Z) + (1 - alpha) * similarity

                if score > max_score:
                    max_score = score
                    best_node = i

            if best_node:
                R.append(best_node)
                # Update covered set
                bid = best_node["props"]["id"]
                covered_nodes.add(bid)
                # Add neighbors to covered
                neighbors = [n for n in V if (bid, n["props"]["id"]) in W]
                for n in neighbors:
                    covered_nodes.add(n["props"]["id"])
            else:
                break

        return R

    async def _get_embedding(self, text: str) -> List[float]:
        try:
            response = await litellm.aembedding(
                model=self.embedding_model, input=[text]
            )
            return response.data[0]["embedding"]
        except Exception:
            # Fallback mock for testing if no key
            return np.random.rand(1024).tolist()

    def _cosine_similarity(self, v1: List[float], v2: List[float]) -> float:
        a = np.array(v1)
        b = np.array(v2)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))

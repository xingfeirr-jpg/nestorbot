import numpy as np
from typing import List, Dict, Any, Set, Tuple
from loguru import logger
import litellm
import json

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

    async def retrieve(self, query: str, token_budget: int = 2000) -> str:
        """
        Main retrieval method implementing two-stage retrieval.

        Stage I: RepSel - Select diverse, relevant themes and semantics
        Stage II: UncSion - Adaptively include episodes based on uncertainty reduction

        Args:
            query: User query
            token_budget: Maximum tokens for final context

        Returns:
            Formatted context string
        """
        logger.info(f"xMemory: Retrieving for query: {query[:50]}...")

        # 1. Embed Query
        query_embedding = await self._get_embedding(query)

        # ===== Stage I: RepSel =====
        # Select Representative Themes
        candidate_themes = self.store.find_nearest_nodes("Theme", query_embedding, k=20)
        if not candidate_themes:
            logger.warning("No themes found in database")
            return ""

        selected_themes = self._repsel(
            candidate_themes, query_embedding, alpha=0.5, budget=5
        )
        logger.debug(f"Stage I: Selected {len(selected_themes)} themes")

        # Select Representative Semantics
        candidate_semantics = []
        theme_ids = [t["props"]["id"] for t in selected_themes]

        # Get semantics from selected themes
        for tid in theme_ids:
            semantics = self.store.get_semantics_in_theme(tid)
            for s in semantics:
                sem_emb = s["embedding"]
                s["score"] = self._cosine_similarity(query_embedding, sem_emb)
                candidate_semantics.append({"props": s, "score": s["score"]})

        # Also add direct semantic matches
        direct_semantics = self.store.find_nearest_nodes(
            "Semantic", query_embedding, k=20
        )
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
        logger.debug(f"Stage I: Selected {len(selected_semantics)} semantics")

        # ===== Stage II: UncSion =====
        # Build coarse context from themes and semantics
        coarse_context = self._build_coarse_context(selected_themes, selected_semantics)

        # Gather candidate episodes from selected semantics
        candidate_episodes = []
        for s in selected_semantics:
            res = self.store.execute_cypher(
                """
                MATCH (s:Semantic {id: $sid})-[:DERIVED_FROM]->(e:Episode)
                RETURN e.id as id, e.summary as summary, e.timestamp as timestamp,
                       e.embedding as embedding
            """,
                {"sid": s["props"]["id"]},
            )
            for ep in res:
                if ep["id"] not in [e["id"] for e in candidate_episodes]:
                    # Compute episode-query similarity for ranking
                    ep_emb = ep.get("embedding", [])
                    if ep_emb:
                        ep["score"] = self._cosine_similarity(query_embedding, ep_emb)
                    else:
                        ep["score"] = 0.5  # Default score if no embedding
                    candidate_episodes.append(ep)

        # Rank episodes by combined score (similarity + semantic support)
        candidate_episodes.sort(key=lambda x: x["score"], reverse=True)
        logger.debug(f"Stage II: Found {len(candidate_episodes)} candidate episodes")

        # Adaptive inclusion with uncertainty gating
        final_episodes, expand_to_messages = await self._adaptive_episode_inclusion(
            query, coarse_context, candidate_episodes, token_budget
        )

        logger.info(
            f"Stage II: Included {len(final_episodes)} episodes, "
            f"{len(expand_to_messages)} expanded to messages"
        )

        # Format final context
        context_parts = [coarse_context]

        if final_episodes:
            context_parts.append("\n\n## Detailed Episodes\n")
            for ep in final_episodes:
                ep_id = ep.get("id")
                ts = ep.get("timestamp", "")
                summary = ep.get("summary", "")

                # Check if this episode should be expanded to original messages
                if ep_id in expand_to_messages:
                    context_parts.append(f"\n### Episode [{ts}]\n")
                    # Retrieve and format original messages
                    messages = self.store.get_episode_messages(ep_id)
                    if messages:
                        for msg in messages:
                            role = msg.get("role", "unknown")
                            content = msg.get("content", "")
                            msg_ts = msg.get("timestamp", "")
                            context_parts.append(f"[{msg_ts}] {role}: {content}\n")
                    else:
                        # Fallback to summary if messages not available
                        context_parts.append(f"{summary}\n")
                else:
                    # Just use episode summary
                    context_parts.append(f"[{ts}] {summary}\n")

        return "".join(context_parts)

    def _build_coarse_context(
        self, selected_themes: List[Dict], selected_semantics: List[Dict]
    ) -> str:
        """
        Build coarse-grained context from selected themes and semantics.

        Paper: "We then include episodes only when they sufficiently reduce the
        reader's predictive uncertainty; for included episodes, we optionally
        expand to original messages when further uncertainty reduction justifies
        the added tokens."
        """
        parts = []

        # Add theme summaries
        if selected_themes:
            parts.append("## Relevant Topics\n")
            for t in selected_themes:
                title = t["props"].get("title", "Untitled")
                parts.append(f"- {title}\n")

        # Add semantic facts
        if selected_semantics:
            parts.append("\n## Key Facts\n")
            for s in selected_semantics:
                content = s["props"].get("content", "")
                if content:
                    parts.append(f"- {content}\n")

        return "".join(parts)

    async def _adaptive_episode_inclusion(
        self,
        query: str,
        coarse_context: str,
        candidate_episodes: List[Dict],
        token_budget: int,
    ) -> Tuple[List[Dict], Set[str]]:
        """
        Stage II: Uncertainty-based adaptive episode inclusion (UncSion).

        Paper: "We then include episodes only when they sufficiently reduce the
        reader's predictive uncertainty; for included episodes, we optionally
        expand to original messages when further uncertainty reduction justifies
        the added tokens."

        Args:
            query: User query
            coarse_context: High-level context from themes/semantics
            candidate_episodes: Ranked episodes to consider
            token_budget: Maximum tokens allowed

        Returns:
            Tuple of (included_episodes, episode_ids_to_expand_to_messages)
        """
        UNCERTAINTY_THRESHOLD = 0.05  # Minimum info gain to include episode
        MESSAGE_EXPANSION_THRESHOLD = 0.08  # Higher threshold for message expansion
        MIN_EPISODES = 1  # Always include at least 1 episode if available
        MAX_EPISODES = 10  # Hard limit

        if not candidate_episodes:
            return [], set()

        included_episodes = []
        expand_to_messages = set()  # Episode IDs that should show original messages
        current_context = coarse_context
        current_tokens = self._estimate_tokens(current_context)

        # Compute initial uncertainty
        prev_uncertainty = await self._compute_uncertainty(query, current_context)
        logger.debug(f"Initial uncertainty: {prev_uncertainty:.4f}")

        for i, episode in enumerate(candidate_episodes):
            if len(included_episodes) >= MAX_EPISODES:
                logger.debug("Reached max episodes limit")
                break

            # Check token budget for episode summary
            episode_text = f"[{episode.get('timestamp', '')}] {episode.get('summary', '')}"
            episode_tokens = self._estimate_tokens(episode_text)

            if current_tokens + episode_tokens > token_budget:
                logger.debug(f"Token budget exceeded at episode {i}")
                break

            # Compute uncertainty with episode summary added
            trial_context = current_context + "\n\n" + episode_text
            new_uncertainty = await self._compute_uncertainty(query, trial_context)

            # Information gain from episode summary
            info_gain = prev_uncertainty - new_uncertainty
            logger.debug(
                f"Episode {i}: uncertainty {prev_uncertainty:.4f} -> {new_uncertainty:.4f}, "
                f"gain={info_gain:.4f}"
            )

            # Include if reduces uncertainty OR if we need minimum episodes
            if info_gain > UNCERTAINTY_THRESHOLD or len(included_episodes) < MIN_EPISODES:
                included_episodes.append(episode)
                current_context = trial_context
                current_tokens += episode_tokens
                prev_uncertainty = new_uncertainty
                logger.debug(f"✓ Included episode {i} (gain={info_gain:.4f})")

                # Check if expanding to original messages would help further
                # (Only for high-value episodes with significant info gain)
                if info_gain > MESSAGE_EXPANSION_THRESHOLD:
                    messages = self.store.get_episode_messages(episode.get("id"))
                    if messages:
                        # Estimate tokens for full messages
                        messages_text = "\n".join(
                            [
                                f"[{m.get('timestamp', '')}] {m.get('role', '')}: {m.get('content', '')}"
                                for m in messages
                            ]
                        )
                        messages_tokens = self._estimate_tokens(messages_text)

                        # Check if we have budget and if it reduces uncertainty further
                        if current_tokens + messages_tokens <= token_budget:
                            trial_with_messages = (
                                current_context.replace(episode_text, messages_text)
                            )
                            uncertainty_with_messages = await self._compute_uncertainty(
                                query, trial_with_messages
                            )
                            message_gain = (
                                new_uncertainty - uncertainty_with_messages
                            )

                            if message_gain > 0.02:  # Small threshold for message expansion
                                expand_to_messages.add(episode.get("id"))
                                current_context = trial_with_messages
                                current_tokens += messages_tokens - episode_tokens
                                prev_uncertainty = uncertainty_with_messages
                                logger.debug(
                                    f"  ✓ Expanded to messages (gain={message_gain:.4f})"
                                )
            else:
                # Early stopping: no more improvement
                logger.debug(f"✗ Early stop at episode {i} (insufficient gain)")
                break

        return included_episodes, expand_to_messages

    async def _compute_uncertainty(self, query: str, context: str) -> float:
        """
        Compute reader's predictive uncertainty given query and context.

        Paper: "We employ early stopping when additional episodes fail to
        improve certainty."

        Ideally uses LLM output logits to compute entropy. Since many APIs
        don't provide logits, we use a practical approximation:
        - Ask LLM to rate confidence in answering the query
        - Higher confidence = lower uncertainty

        Returns:
            Uncertainty score in [0, 1], where 1 = maximum uncertainty
        """
        # Simplified uncertainty estimation via confidence rating
        prompt = f"""Given the following context, rate your confidence (0-10) in answering this query.
Only respond with a number from 0 (no confidence) to 10 (complete confidence).

Context:
{context[:1000]}

Query: {query}

Confidence (0-10):"""

        try:
            response = await self.llm.chat_small_model(
                [{"role": "user", "content": prompt}],
                temperature=0.0,
            )

            # Parse confidence score
            content = response.content.strip()
            # Extract first number found
            import re

            match = re.search(r"\d+", content)
            if match:
                confidence = float(match.group())
                confidence = max(0, min(10, confidence))  # Clamp to [0, 10]
                # Convert to uncertainty: high confidence = low uncertainty
                uncertainty = 1.0 - (confidence / 10.0)
                return uncertainty
            else:
                logger.warning(f"Failed to parse confidence: {content}")
                return 0.5  # Default medium uncertainty

        except Exception as e:
            logger.warning(f"Uncertainty computation failed: {e}")
            return 0.5  # Default medium uncertainty

    def _estimate_tokens(self, text: str) -> int:
        """
        Estimate token count for text.
        Rough approximation: 1 token ≈ 4 characters for English.
        """
        return len(text) // 4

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

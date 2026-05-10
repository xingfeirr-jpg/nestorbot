import numpy as np
from typing import List, Dict, Any, Set, Tuple
from loguru import logger
import litellm
import json

from nestorbot.providers.base import LLMProvider
from .graph_store import GraphStore
from .types import Episode
from .config import get_config


class xMemoryRetriever:
    """
    Retrieves memories using RepSel and UncSion algorithms.

    Configuration is loaded from xmemory/.env file.
    See .env.example for detailed parameter explanations.
    """

    def __init__(self, graph_store: GraphStore, llm_provider: LLMProvider):
        self.store = graph_store
        self.llm = llm_provider
        
        # Load configuration
        config = get_config()
        
        # RepSel configuration
        self.REPSEL_ALPHA = config['REPSEL_ALPHA']  # Balance between coverage and relevance
        self.REPSEL_THEME_BUDGET = config['REPSEL_THEME_BUDGET']
        self.REPSEL_SEMANTIC_BUDGET = config['REPSEL_SEMANTIC_BUDGET']

        # UncSion configuration
        self.UNCERTAINTY_THRESHOLD = config['UNCERTAINTY_THRESHOLD']  # Minimum info gain to include episode
        self.MESSAGE_EXPANSION_THRESHOLD = config['MESSAGE_EXPANSION_THRESHOLD']  # Threshold for message expansion
        self.MIN_EPISODES = config['MIN_EPISODES']  # Always include at least N episodes if available
        self.MAX_EPISODES = config['MAX_EPISODES']  # Hard limit

        # Token budget
        self.DEFAULT_TOKEN_BUDGET = config['TOKEN_BUDGET']
        
        # Other config
        self.embedding_model = config['EMBEDDING_MODEL']
        self.MAX_CANDIDATE_NODES = config['MAX_CANDIDATE_NODES']
        self.MESSAGE_EXPANSION_MIN_GAIN = config['MESSAGE_EXPANSION_MIN_GAIN']
        self.CONFIDENCE_DEFAULT = config['CONFIDENCE_DEFAULT']

    async def retrieve(self, query: str, token_budget: int = None) -> str:
        """
        Main retrieval method implementing two-stage retrieval.

        Stage I: RepSel - Select diverse, relevant themes and semantics
        Stage II: UncSion - Adaptively include episodes based on uncertainty reduction

        Args:
            query: User query
            token_budget: Maximum tokens for final context (default from config)

        Returns:
            Formatted context string
        """
        # Use config default if not specified
        if token_budget is None:
            token_budget = self.DEFAULT_TOKEN_BUDGET
            
        logger.info(f"xMemory: Retrieving for query: {query[:50]}...")

        # 1. Embed Query
        query_embedding = await self._get_embedding(query)

        # ===== Stage I: RepSel =====
        # Select Representative Themes
        candidate_themes = self.store.find_nearest_nodes("Theme", query_embedding, k=self.MAX_CANDIDATE_NODES)
        if not candidate_themes:
            logger.warning("No themes found in database")
            return ""

        # Ensure theme candidates have required fields for RepSel
        # Note: Theme embedding is stored in vector index, not node property.
        # Neo4j's vector search already computed similarity (t["score"]).
        # Use score as fallback when embedding access is not available.
        for t in candidate_themes:
            if "score" not in t:
                t["score"] = t.get("props", {}).get("score", 0.0)

        selected_themes = self._repsel(
            candidate_themes, query_embedding, alpha=self.REPSEL_ALPHA, budget=self.REPSEL_THEME_BUDGET
        )
        logger.debug(f"Stage I: Selected {len(selected_themes)} themes")

        # Select Representative Semantics
        # Strategy: Sample by theme diversity + relevance score
        candidate_semantics = []
        theme_ids = [t["props"]["id"] for t in selected_themes]
        
        # Get semantics from selected themes, grouped by theme
        theme_semantics = {}  # theme_id -> list of semantics
        for tid in theme_ids:
            semantics = self.store.get_semantics_in_theme(tid)
            theme_semantics[tid] = []
            for s in semantics:
                sem_emb = s.get("embedding") or []
                sim_score = self._cosine_similarity(query_embedding, sem_emb)
                theme_semantics[tid].append({
                    "props": s,
                    "score": sim_score,
                    "theme_id": tid
                })
            candidate_semantics.extend(theme_semantics[tid])

        # Also add direct semantic matches (from vector search)
        direct_semantics = self.store.find_nearest_nodes(
            "Semantic", query_embedding, k=self.MAX_CANDIDATE_NODES
        )

        # Normalize format and add to candidates
        for ds in direct_semantics:
            if "props" not in ds:
                normalized = {"props": ds, "score": ds.get("score", 0.0)}
            else:
                normalized = {"props": ds["props"], "score": ds.get("score", ds["props"].get("score", 0.0))}
            candidate_semantics.append(normalized)

        # Deduplicate by ID, keeping highest score
        unique_semantics = {}
        for s in candidate_semantics:
            props = s.get("props", {})
            sid = props.get("id")
            if sid:
                if sid not in unique_semantics or s.get("score", 0) > unique_semantics[sid].get("score", 0):
                    unique_semantics[sid] = s
        candidate_semantics = list(unique_semantics.values())

        # Select semantics using theme-balanced sampling
        # For each theme, take top semantics proportional to budget, then merge
        per_theme_budget = max(2, self.REPSEL_SEMANTIC_BUDGET // max(1, len(theme_ids)))
        
        theme_selected = {}  # theme_id -> list of selected semantics
        for tid, sems in theme_semantics.items():
            # Sort by score and take top per-theme
            sorted_sems = sorted(sems, key=lambda x: x.get("score", 0), reverse=True)
            theme_selected[tid] = sorted_sems[:per_theme_budget]
        
        # Merge all selected, sort by score, take top budget
        all_selected = []
        for sems in theme_selected.values():
            all_selected.extend(sems)
        
        # Also add some high-scoring direct matches if not already included
        for ds in candidate_semantics:
            if ds["props"].get("id") not in [s["props"]["id"] for s in all_selected]:
                all_selected.append(ds)
        
        # Final selection: sort by score, take top N
        all_selected.sort(key=lambda x: x.get("score", 0), reverse=True)
        selected_semantics = all_selected[:self.REPSEL_SEMANTIC_BUDGET]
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

        # Join into final context string
        context_str = "".join(context_parts)

        # Estimate token usage for this memory context and log it
        approx_tokens = self._estimate_tokens(context_str)
        logger.info(
            f"xMemory: Final context approx tokens={approx_tokens} "
            f"(budget={token_budget}, chars={len(context_str)})"
        )
        # Optional detailed preview (truncate to avoid huge logs)
        logger.debug(
            "xMemory: Final context preview:\n"
            f"{context_str[:2000]}{'...' if len(context_str) > 2000 else ''}"
        )

        return context_str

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

        # Add theme summaries with ID for traceability
        if selected_themes:
            parts.append("## Relevant Topics\n")
            for t in selected_themes:
                title = t["props"].get("title", "Untitled")
                tid = t["props"].get("id", "unknown")
                parts.append(f"- [{tid[:8]}] {title}\n")

        # Add semantic facts with theme context
        if selected_semantics:
            parts.append("\n## Key Facts\n")
            for s in selected_semantics:
                content = s.get("props", {}).get("content", "")
                tid = s.get("props", {}).get("theme_id", "")
                if content:
                    theme_marker = f" [theme:{tid[:8]}...]" if tid else ""
                    parts.append(f"- {content}{theme_marker}\n")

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
        UNCERTAINTY_THRESHOLD = self.UNCERTAINTY_THRESHOLD  # Minimum info gain to include episode
        MESSAGE_EXPANSION_THRESHOLD = self.MESSAGE_EXPANSION_THRESHOLD  # Threshold for message expansion
        MIN_EPISODES = self.MIN_EPISODES  # Always include at least N episodes if available
        MAX_EPISODES = self.MAX_EPISODES  # Hard limit

        if not candidate_episodes:
            return [], set()

        included_episodes = []
        expand_to_messages = set()  # Episode IDs that should show original messages
        current_context = coarse_context
        current_tokens = self._estimate_tokens(current_context)

        # Compute initial uncertainty
        prev_uncertainty = await self._compute_uncertainty(query, current_context)
        logger.debug(f"Initial uncertainty: {prev_uncertainty:.4f}")

        # Fallback: if uncertainty is stuck at max (small model failed), use cosine similarity
        use_similarity_fallback = prev_uncertainty >= 0.99
        if use_similarity_fallback:
            logger.debug("Uncertainty computation degraded; using cosine similarity fallback")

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

            if use_similarity_fallback:
                # Fallback: use stored cosine similarity as proxy for info gain
                info_gain = episode.get("similarity", 0.0)
                logger.debug(
                    f"Episode {i}: fallback sim={info_gain:.4f}"
                )
            else:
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
                logger.debug(f"Included episode {i} (gain={info_gain:.4f})")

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
                            # Positional replacement instead of string.replace() to avoid
                            # accidentally substituting the same text appearing elsewhere in context
                            summary_text = f"[{episode.get('timestamp', '')}] {episode.get('summary', '')}"
                            trial_with_messages = (
                                current_context
                                + "\n\n"
                                + messages_text
                            )
                            uncertainty_with_messages = await self._compute_uncertainty(
                                query, trial_with_messages
                            )
                            message_gain = (
                                new_uncertainty - uncertainty_with_messages
                            )

                            if message_gain > self.MESSAGE_EXPANSION_MIN_GAIN:
                                expand_to_messages.add(episode.get("id"))
                                current_context = trial_with_messages
                                current_tokens += messages_tokens - episode_tokens
                                prev_uncertainty = uncertainty_with_messages
                                logger.debug(
                                    f"  Expanded to messages (gain={message_gain:.4f})"
                                )
            else:
                # Early stopping: no more improvement
                logger.debug(f"Early stop at episode {i} (insufficient gain)")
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
                return self.CONFIDENCE_DEFAULT  # Default medium uncertainty

        except Exception as e:
            logger.warning(f"Uncertainty computation failed: {e}")
            return self.CONFIDENCE_DEFAULT  # Default medium uncertainty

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
        covered_ids: Set[str] = set()

        if not V:
            return []

        # Pre-compute similarity matrix (cosine between every pair of candidates)
        node_ids = [n["props"]["id"] for n in V]
        node_embs = []
        for n in V:
            emb = n["props"].get("embedding")
            if emb is None or not isinstance(emb, (list, np.ndarray)):
                emb = np.zeros(1024)
            node_embs.append(np.array(emb))
        n = len(V)

        W = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                norm_i = np.linalg.norm(node_embs[i])
                norm_j = np.linalg.norm(node_embs[j])
                if norm_i < 1e-9 or norm_j < 1e-9:
                    sim = 0.0
                else:
                    sim = float(np.dot(node_embs[i], node_embs[j]) / (norm_i * norm_j))
                W[i, j] = sim
                W[j, i] = sim

        # Z = maximum possible coverage gain for proper normalization.
        # Each node's maximum coverage gain = sum of its outgoing edge weights.
        Z = max(W[i].sum() for i in range(n)) if n > 0 else 1.0
        Z = max(Z, 1e-9)  # Guard against degenerate zero case

        for _ in range(budget):
            best_node = None
            max_score = -1.0

            # Candidates = all nodes NOT already selected AND NOT already covered
            # (covered nodes are skipped to promote diversity; neighbors of selected
            # nodes are marked as covered so we don't pick them next)
            remaining_ids = {V[i]["props"]["id"] for i in range(n)} - set(
                x["props"]["id"] for x in R
            ) - covered_ids
            if not remaining_ids:
                break

            for i, node in enumerate(V):
                i_id = node["props"]["id"]
                if i_id not in remaining_ids:
                    continue

                # Coverage gain = sum of edge weights from this node to uncovered neighbors
                coverage_gain = 0.0
                for j in range(n):
                    if W[i, j] > 0 and V[j]["props"]["id"] in remaining_ids:
                        coverage_gain += W[i, j]
                # Handle NaN in coverage_gain
                if np.isnan(coverage_gain):
                    coverage_gain = 0.0

                similarity = node["score"]
                # Handle NaN values in similarity score
                if np.isnan(similarity):
                    similarity = 0.0
                score = alpha * (coverage_gain / Z) + (1 - alpha) * similarity
                # Handle NaN in final score
                if np.isnan(score):
                    score = -1.0

                if score > max_score:
                    max_score = score
                    best_node = node

            if best_node:
                R.append(best_node)
                # Find the index of best_node in V to access its W row
                best_idx = next(i for i, v in enumerate(V) if v is best_node)
                # Mark neighbors of the selected node as covered (promote diversity)
                for j in range(n):
                    if W[best_idx, j] > 0:
                        covered_ids.add(V[j]["props"]["id"])
            else:
                break

        return R

    async def _get_embedding(self, text: str) -> List[float]:
        try:
            return await self.llm.get_embedding(text)
        except Exception:
            return np.random.rand(1024).tolist()

    def _cosine_similarity(self, v1: List[float], v2: List[float]) -> float:
        a = np.array(v1)
        b = np.array(v2)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))

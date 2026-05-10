import uuid
import json
import numpy as np
import litellm
import pathlib
import os
from loguru import logger
from typing import List, Any, Dict, Optional
from sklearn.cluster import KMeans

from nestorbot.providers.base import LLMProvider
from .types import Theme, Semantic, Episode, MessageBlock
from .graph_store import GraphStore
from .config import get_config
from nestorbot.utils.util import _load_prompts


class xMemoryManager:
    """
    Manages the lifecycle of xMemory:
    - Stage 1: Boundary Detection (Buffer -> Episode Cut)
    - Stage 2: Episode Generation (Summarize & Embed)
    - Stage 3: Semantic Extraction (From Episode -> Facts)
    - Stage 4: Structure Management (Theme Assignment & Optimization)
    """

    def __init__(self, graph_store: GraphStore, llm_provider: LLMProvider):
        self.store = graph_store
        self.llm = llm_provider

        # Load configuration
        config = get_config()

        # Buffer for Stage 1
        self.buffer: List[Dict[str, Any]] = []
        # NOTE: buffer is a list of message dicts (usually grows by 2 per user turn: [user, assistant])
        self.MAX_BUFFER_SIZE = int(os.getenv("XMEMORY_MAX_BUFFER_SIZE", "20"))
        # For debugging / testing: flush to Neo4j after every add_memory call
        self.FLUSH_EVERY_ADD = os.getenv("XMEMORY_FLUSH_EVERY_ADD", "0") in (
            "1",
            "true",
            "True",
            "yes",
            "YES",
        )

        # Structure optimization parameters
        self.MAX_THEME_SIZE = config.get('MAX_THEME_SIZE', 12)  # Theme size threshold for split
        self.MIN_THEME_SIZE = config.get('MIN_THEME_SIZE', 3)   # Theme size threshold for merge
        self.K_NEIGHBORS = config.get('K_NEIGHBORS', 5)         # Top-k neighbors for kNN graph
        self.MAX_KNN_SEMANTICS = config.get('MAX_KNN_SEMANTICS', 3000)  # Max semantics for kNN update

        # Theme assignment parameters
        self.SIMILARITY_THRESHOLD = config.get('SIMILARITY_THRESHOLD', 0.6)  # Theme match threshold

        # Load Prompts
        self.prompts = _load_prompts()

    async def get_embedding(self, text: str) -> List[float]:
        """Generate embedding for text."""
        return await self.llm.get_embedding(text)

    async def add_memory(self, latest_interaction: List[Dict[str, Any]]):
        """
        Main entry point. Adds new messages to buffer and processes pipeline.

        Args:
            latest_interaction: A list of new messages (usually [User, Assistant]).
        """
        if not latest_interaction:
            return

        logger.info("xMemory: Processing new messages...")

        # Check if prompts are loaded
        if not self.prompts:
            logger.error("xMemory prompts not loaded! Skipping.")
            return

        # Case 1: Buffer is full → force flush
        if len(self.buffer) + len(latest_interaction) > self.MAX_BUFFER_SIZE:
            logger.info("xMemory: Buffer full, flushing episode.")
            # Process existing buffer as Episode
            if self.buffer:
                await self._process_episode(self.buffer)
            # Start new buffer with new messages
            self.buffer = list(latest_interaction)
            return

        # Case 2: Buffer not full → ask small model if boundary
        if self.buffer:
            try:
                should_split = await self._detect_boundary(
                    self.buffer, latest_interaction
                )
                if should_split:
                    logger.info(
                        "xMemory: Boundary detected by model. Flushing episode."
                    )
                    await self._process_episode(self.buffer)
                    self.buffer = list(latest_interaction)
                    return
            except Exception as e:
                logger.warning(f"Boundary detection failed: {e}")

        # No split → just append to buffer
        self.buffer.extend(latest_interaction)
        logger.info(f"xMemory: Buffered. Current buffer size: {len(self.buffer)}")

        if self.FLUSH_EVERY_ADD and self.buffer:
            logger.info("xMemory: FLUSH_EVERY_ADD enabled, flushing episode now.")
            try:
                await self._process_episode(self.buffer)
            finally:
                # Always clear buffer to avoid repeated writes on next call
                self.buffer = []

    async def _process_episode(self, messages: List[Dict[str, Any]]):
        """Execute Stage 2, 3, 4 for a finalized episode."""
        if not messages:
            return

        # Stage 2: Episode Generation
        episode_data = await self._generate_episode(messages)

        if not episode_data:
            logger.error("Failed to generate episode.")
            return

        episode_id = str(uuid.uuid4())
        # Use generated timestamp if valid, else fallback to last message
        timestamp = episode_data.get("timestamp", messages[-1].get("timestamp", ""))

        # Generate embedding for episode summary
        episode_summary = episode_data.get("content", "No content generated")
        episode_embedding = await self.get_embedding(episode_summary)

        episode = Episode(
            id=episode_id,
            summary=episode_summary,
            messages=[
                MessageBlock(
                    content=m["content"],
                    role=m["role"],
                    timestamp=m.get("timestamp", ""),
                )
                for m in messages
            ],
            embedding=episode_embedding,
            timestamp=timestamp,
            metadata={"title": episode_data.get("title", "Untitled Episode")},
        )
        self.store.add_episode(episode)

        # Stage 3: Semantic Extraction (From Episode Content)
        semantics_texts = await self._extract_semantics(
            episode.summary
        )  # summary is the narrative content

        affected_theme_ids = set()

        for text in semantics_texts:
            # Check duplicates? (Optional: vector search against all semantics? Expensive.)
            # For now, trust LLM specificty or simple text check?
            # Skipping dedup for MVP speed, relies on LLM "Extract distinct...".

            embedding = await self.get_embedding(text)
            semantic_id = str(uuid.uuid4())

            # Stage 4: Structure Management (Assign to Theme)
            theme_id = await self._assign_to_theme(
                embedding, text
            )  # Pass text for title gen if needed

            semantic = Semantic(
                id=semantic_id,
                content=text,
                embedding=embedding,
                episode_id=episode_id,
                theme_id=theme_id,
            )
            self.store.add_semantic(semantic)

            if theme_id:
                affected_theme_ids.add(theme_id)

        # Stage 4a: Update centroids for affected themes
        # mu_k = (1/n_k) * Sum(x_i), ensures centroid stays accurate
        for tid in affected_theme_ids:
            self._update_theme_centroid(tid)

        # Stage 4b: Optimize Structure (Split/Merge)
        await self._optimize_structure(list(affected_theme_ids))

        # Stage 4c: Update kNN Graph for affected themes and their semantics
        await self._update_knn_graph(list(affected_theme_ids))

    # --- LLM Helper Methods ---

    async def _detect_boundary(
        self, history: List[Dict], latest_interaction: List[Dict]
    ) -> bool:
        """
        Stage 1: Call small model with BOUNDARY_DETECT prompt.
        Messages already contain timestamps, so the model can judge
        time gaps, topic changes, and intent transitions by itself.
        Returns True if should split, False otherwise.
        """
        # Format history with timestamps for the model
        history_text = "\n".join(
            [
                f"[{m.get('timestamp', '')}] {m['role']}: {m['content']}"
                for m in history[-10:]
            ]
        )
        new_text = "\n".join(
            [
                f"[{m.get('timestamp', '')}] {m['role']}: {m['content']}"
                for m in latest_interaction
            ]
        )

        prompt = (
            self.prompts["boundary"]
            .replace("{conversation_history}", history_text)
            .replace("{new_messages}", new_text)
        )

        response = await self.llm.chat_small_model(
            [{"role": "user", "content": prompt}], temperature=0.3
        )
        content = response.content.strip()

        # Parse JSON response
        try:
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[1].strip()

            result = json.loads(content)
            should_split = result.get("should_split", False)
            logger.info(f"Boundary detection result: should_split={should_split}")
            return should_split
        except Exception:
            logger.warning(f"Failed to parse boundary JSON: {content}")
            return False

    async def _generate_episode(self, messages: List[Dict]) -> Dict[str, str]:
        """Stage 2: Generates structured episode from messages using small model."""
        conversation = "\n".join(
            [
                f"[{m.get('timestamp', '')}] {m['role']}: {m['content']}"
                for m in messages
            ]
        )

        prompt = (
            self.prompts["episode"]
            .replace("{conversation}", conversation)
            .replace("{boundary reason}", "Topic boundary detected")
        )

        response = await self.llm.chat_small_model(
            [{"role": "user", "content": prompt}], temperature=0.1
        )

        content = response.content.strip()
        try:
            # Handle potential markdown wrapping
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[1].strip()

            return json.loads(content)
        except Exception:
            logger.warning(f"Failed to parse episode JSON: {content}")
            return {}

    async def _extract_semantics(self, episode_content: str) -> List[str]:
        """Stage 3: Extracts facts from episode narrative."""
        prompt = self.prompts["semantic"].replace("{episodes}", episode_content)

        try:
            response = await self.llm.chat_small_model(
                [{"role": "user", "content": prompt}], temperature=0.1
            )
            response_text = response.content or ""

            cleaned_text = (
                response_text.replace("```json", "").replace("```", "").strip()
            )

            if not cleaned_text:
                return []

            semantics = json.loads(cleaned_text)

            if isinstance(semantics, dict):
                semantics = [semantics]
            elif not isinstance(semantics, list):
                print(f"Warning: LLM returned unexpected type: {type(semantics)}")
                return []

            fact_list = [
                item.get("fact_content", "").strip()
                for item in semantics
                if isinstance(item, dict) and item.get("fact_content")
            ]

            print(f"Extracted {len(fact_list)} semantics")

            return fact_list

        except json.JSONDecodeError as e:
            print(f"JSON Parsing Failed: {e}\nRaw Text: {response_text}")
            return []
        except Exception as e:
            print(f"Unexpected error in _extract_semantics: {e}")
            return []

    async def _generate_theme_title(self, semantics_text: str) -> str:
        """Helper to name a new theme."""
        prompt = self.prompts["theme"].replace("{factual_statements}", semantics_text)
        response = await self.llm.chat_small_model(
            [{"role": "user", "content": prompt}], temperature=0.3
        )
        return response.content.strip().strip('"')

    # --- Structure Logic ---

    async def _assign_to_theme(self, embedding: List[float], semantic_text: str) -> str:
        """Find best theme or create new one."""
        nearest = self.store.find_nearest_nodes("Theme", embedding, k=1)

        if nearest and nearest[0]["score"] > self.SIMILARITY_THRESHOLD:
            # Found a good match
            return nearest[0]["props"]["id"]
        else:
            # Create new Theme
            logger.info("xMemory: Creating new Theme")
            new_theme_id = str(uuid.uuid4())

            # Generate title from the first semantic
            title = await self._generate_theme_title(semantic_text)

            new_theme = Theme(
                id=new_theme_id,
                title=title,
                embedding=embedding,
            )
            self.store.add_theme(new_theme)
            return new_theme_id

    def _update_theme_centroid(self, theme_id: str):
        """
        Recompute centroid embedding for a theme.
        mu_k = (1/n_k) * Sum_{i in C_k} x_i
        """
        semantics = self.store.get_semantics_in_theme(theme_id)
        if not semantics:
            return

        embeddings = np.array([s["embedding"] for s in semantics])
        centroid = np.mean(embeddings, axis=0).tolist()
        self.store.update_theme_embedding(theme_id, centroid)
        logger.debug(
            f"Updated centroid for theme {theme_id} ({len(semantics)} semantics)"
        )

    async def _optimize_structure(self, affected_theme_ids: List[str]):
        """
        Dynamic Structure Optimization using f(P) = SparsityScore + SemScore.
        1. Guided Split: large themes (n_k > MAX_THEME_SIZE) → try K-Means splits, pick max f(P)
        2. Guided Merge: small themes (n_k < MIN_THEME_SIZE) → try merging with neighbors, pick max f(P)
        """
        # Load current partition snapshot from DB
        all_bundles = self._build_theme_bundles()

        if not all_bundles:
            return

        # --- Guided Split ---
        for tid in affected_theme_ids:
            bundle = next((b for b in all_bundles if b["id"] == tid), None)
            if bundle and len(bundle["sem_embeddings"]) > self.MAX_THEME_SIZE:
                logger.info(
                    f"xMemory: Theme {tid} has {len(bundle['sem_embeddings'])} semantics, "
                    f"attempting guided split..."
                )
                await self._guided_split(tid, all_bundles)
                # Reload bundles after structural change
                all_bundles = self._build_theme_bundles()

        # --- Guided Merge ---
        await self._guided_merge(all_bundles)

    def _build_theme_bundles(self) -> List[Dict[str, Any]]:
        """
        Load all themes and their semantic embeddings from DB into memory.
        Returns a list of bundles for in-memory objective computation.

        Each bundle: {
            "id": str,
            "centroid": np.ndarray,
            "sem_embeddings": List[np.ndarray],
            "sem_ids": List[str],
            "sem_contents": List[str],
        }
        """
        themes_data = self.store.get_all_themes_embeddings()
        bundles = []
        for t in themes_data:
            sems = self.store.get_semantics_in_theme(t["id"])
            bundles.append(
                {
                    "id": t["id"],
                    "centroid": np.array(t["embedding"]),
                    "sem_embeddings": [np.array(s["embedding"]) for s in sems],
                    "sem_ids": [s["id"] for s in sems],
                    "sem_contents": [s.get("content", "") for s in sems],
                }
            )
        return bundles

    def _compute_objective(self, bundles: List[Dict[str, Any]]) -> float:
        """
        Compute f(P) = SparsityScore(P) + SemScore(P) entirely in memory.
        Used for evaluating hypothetical partition changes (split/merge trials)
        without modifying the database.

        Args:
            bundles: List of theme bundles, each with "centroid" and "sem_embeddings".
        """
        K = len(bundles)
        if K == 0:
            return 0.0

        n_k_list = [len(b["sem_embeddings"]) for b in bundles]
        N = sum(n_k_list)
        if N == 0:
            return 0.0

        # --- Eq. 2: SparsityScore = N^2 / (K * Sum(n_k^2)) ---
        sum_sq_nk = sum(n**2 for n in n_k_list)
        if sum_sq_nk == 0:
            return 0.0
        sparsity = (N**2) / (K * sum_sq_nk)

        # --- Eq. 3: SemScore ---
        centroids = [b["centroid"] for b in bundles]

        # Cohesion_k = 1/n_k * Sum cos(x_i, mu_k)
        cohesion_list = []
        for k in range(K):
            sems = bundles[k]["sem_embeddings"]
            n_k = n_k_list[k]
            if n_k == 0:
                cohesion_list.append(0.0)
                continue
            mu_k = centroids[k]
            mu_k_norm = np.linalg.norm(mu_k) + 1e-9
            cos_sum = sum(
                np.dot(x, mu_k) / ((np.linalg.norm(x) + 1e-9) * mu_k_norm) for x in sems
            )
            cohesion_list.append(cos_sum / n_k)

        if K == 1:
            return sparsity + cohesion_list[0]

        # s_k = max_{j!=k} cos(mu_k, mu_j)
        s_k_list = []
        for i in range(K):
            max_sim = -1.0
            for j in range(K):
                if i == j:
                    continue
                sim = np.dot(centroids[i], centroids[j]) / (
                    np.linalg.norm(centroids[i]) * np.linalg.norm(centroids[j]) + 1e-9
                )
                max_sim = max(max_sim, sim)
            s_k_list.append(max_sim)

        # Robust statistics
        s_k_arr = np.array(s_k_list)
        m = np.median(s_k_arr)
        sigma = np.median(np.abs(s_k_arr - m)) + 1e-6

        # SemScore = 1/K * Sum( Cohesion_k * g(s_k) )
        sem_score = 0.0
        for k in range(K):
            penalty = np.exp(-((s_k_list[k] - m) ** 2) / (2 * sigma**2))
            sem_score += cohesion_list[k] * penalty
        sem_score /= K

        return sparsity + sem_score

    async def _guided_split(self, theme_id: str, all_bundles: List[Dict[str, Any]]):
        """
        Guided Split: try K-Means with K=2..max_k, pick the split
        that maximizes f(P). Only execute if f(P) improves.
        """
        target_bundle = next((b for b in all_bundles if b["id"] == theme_id), None)
        if not target_bundle:
            return

        sem_embs = target_bundle["sem_embeddings"]
        sem_ids = target_bundle["sem_ids"]
        sem_contents = target_bundle["sem_contents"]
        n = len(sem_embs)

        if n < 4:
            return

        embeddings = np.array(sem_embs)
        base_score = self._compute_objective(all_bundles)

        best_score = base_score
        best_k = None
        best_labels = None
        max_k = min(int(np.sqrt(n)), 5)  # Cap at 5 sub-clusters

        for k in range(2, max_k + 1):
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10).fit(embeddings)
            labels = kmeans.labels_

            # Build hypothetical partition: remove split theme, add k new sub-themes
            trial_bundles = [b for b in all_bundles if b["id"] != theme_id]

            for cluster_idx in range(k):
                mask = labels == cluster_idx
                cluster_embs = [sem_embs[i] for i in range(n) if mask[i]]
                if not cluster_embs:
                    continue
                centroid = np.mean(cluster_embs, axis=0)
                trial_bundles.append(
                    {
                        "id": f"trial_split_{cluster_idx}",
                        "centroid": centroid,
                        "sem_embeddings": cluster_embs,
                        "sem_ids": [sem_ids[i] for i in range(n) if mask[i]],
                        "sem_contents": [sem_contents[i] for i in range(n) if mask[i]],
                    }
                )

            trial_score = self._compute_objective(trial_bundles)
            logger.debug(
                f"Split trial K={k}: f(P) = {trial_score:.4f} (base: {base_score:.4f})"
            )

            if trial_score > best_score:
                best_score = trial_score
                best_k = k
                best_labels = labels

        if best_k is None:
            # Force split if too many semantics (>=14), even without f(P) improvement
            if n >= 14:
                logger.info(
                    f"Guided Split: forcing split for theme {theme_id} ({n} semantics >= 14)"
                )
                # Force K=2 split
                kmeans = KMeans(n_clusters=2, random_state=42, n_init=10).fit(embeddings)
                best_labels = kmeans.labels_
                best_k = 2
            else:
                logger.info(
                    f"Guided Split: no improvement for theme {theme_id}, keeping current."
                )
                return

        # --- Execute the best split ---
        logger.info(
            f"Guided Split: splitting theme {theme_id} into {best_k} sub-themes "
            f"(f(P): {base_score:.4f} → {best_score:.4f})"
        )

        for cluster_idx in range(best_k):
            mask = best_labels == cluster_idx
            cluster_sem_ids = [sem_ids[i] for i in range(n) if mask[i]]
            cluster_embs = embeddings[mask]
            cluster_contents = [sem_contents[i] for i in range(n) if mask[i]]

            if not cluster_sem_ids:
                continue

            new_theme_id = str(uuid.uuid4())
            centroid = np.mean(cluster_embs, axis=0).tolist()

            # Generate title from first few semantics in this cluster
            sample_text = "; ".join(cluster_contents[:3])
            title = await self._generate_theme_title(sample_text)

            new_theme = Theme(id=new_theme_id, title=title, embedding=centroid)
            self.store.add_theme(new_theme)

            # Reassign each semantic to the new theme
            for sid in cluster_sem_ids:
                self.store.reassign_semantic_to_theme(sid, theme_id, new_theme_id)

        # Delete old theme
        self.store.delete_theme(theme_id)
        logger.info(f"Guided Split: theme {theme_id} deleted after split.")

    async def _guided_merge(self, all_bundles: List[Dict[str, Any]]):
        """
        Guided Merge: for each small theme (n_k < MIN_THEME_SIZE), try merging
        with every other theme, pick the merge that maximizes f(P).
        Only execute if f(P) improves.
        """
        base_score = self._compute_objective(all_bundles)
        merged_ids = set()  # Track already-merged themes

        for small in all_bundles:
            if small["id"] in merged_ids:
                continue
            if len(small["sem_embeddings"]) >= self.MIN_THEME_SIZE:
                continue
            if len(small["sem_embeddings"]) == 0:
                # Empty theme → just delete
                self.store.delete_theme(small["id"])
                merged_ids.add(small["id"])
                continue

            best_merge_score = base_score
            best_target = None

            for candidate in all_bundles:
                if candidate["id"] == small["id"] or candidate["id"] in merged_ids:
                    continue

                # Build hypothetical: remove both, add merged
                trial_bundles = [
                    b
                    for b in all_bundles
                    if b["id"] not in (small["id"], candidate["id"])
                    and b["id"] not in merged_ids
                ]

                merged_embs = candidate["sem_embeddings"] + small["sem_embeddings"]
                if not merged_embs:
                    continue
                merged_centroid = np.mean(merged_embs, axis=0)

                trial_bundles.append(
                    {
                        "id": f"merged_{candidate['id']}",
                        "centroid": merged_centroid,
                        "sem_embeddings": merged_embs,
                    }
                )

                trial_score = self._compute_objective(trial_bundles)

                if trial_score > best_merge_score:
                    best_merge_score = trial_score
                    best_target = candidate

            if best_target is None:
                logger.debug(
                    f"Guided Merge: no improvement for theme {small['id']}, keeping."
                )
                continue

            # --- Execute merge ---
            logger.info(
                f"Guided Merge: merging theme {small['id']} "
                f"({len(small['sem_embeddings'])} sems) into {best_target['id']} "
                f"(f(P): {base_score:.4f} → {best_merge_score:.4f})"
            )

            for sid in small["sem_ids"]:
                self.store.reassign_semantic_to_theme(
                    sid, small["id"], best_target["id"]
                )

            # Update centroid of target theme
            self._update_theme_centroid(best_target["id"])

            # Delete the small theme
            self.store.delete_theme(small["id"])
            merged_ids.add(small["id"])

            # Update base score for subsequent merges
            base_score = best_merge_score

    # --- Metrics (The Math) ---

    def calculate_sparsity_score(
        self, themes: List[Theme], total_semantics: int
    ) -> float:
        """
        Eq. 2: N^2 / (K * Sum(n_k^2))
        """
        N = total_semantics
        K = len(themes)
        if K == 0 or N == 0:
            return 0.0

        sum_sq_nk = sum([len(t.semantics) ** 2 for t in themes])
        if sum_sq_nk == 0:
            return 0.0

        return (N**2) / (K * sum_sq_nk)

    def calculate_sem_score(self, themes: List[Theme]) -> float:
        """
        Eq. 3 SemScore (Product Form):
        SemScore(P) = 1/K * Sum_k( Cohesion_k * g(s_k) )

        Where:
        - Cohesion_k = 1/n_k * Sum_{i in C_k} cos(x_i, mu_k)
        - g(s_k) = exp( -(s_k - m)^2 / (2*sigma^2) )
        - s_k = max_{j!=k} cos(mu_k, mu_j)
        - m = median({s_k})
        - sigma = median(|s_k - m|) + epsilon  (MAD robust scale)
        """
        K = len(themes)
        if K == 0:
            return 0.0

        centroids = [t.embedding_np for t in themes]

        # --- Step 1: Compute Cohesion_k for each theme ---
        # Cohesion_k = 1/n_k * Sum_{i in C_k} cos(x_i, mu_k)
        cohesion_list = []
        for k in range(K):
            semantics = self.store.get_semantics_in_theme(themes[k].id)
            n_k = len(semantics)

            if n_k == 0:
                cohesion_list.append(0.0)
                continue

            cos_sum = 0.0
            mu_k = centroids[k]
            mu_k_norm = np.linalg.norm(mu_k) + 1e-9

            for sem in semantics:
                x_i = np.array(sem["embedding"])
                x_i_norm = np.linalg.norm(x_i) + 1e-9
                cos_sim = np.dot(x_i, mu_k) / (x_i_norm * mu_k_norm)
                cos_sum += cos_sim

            cohesion_list.append(cos_sum / n_k)

        # --- Step 2: Handle K=1 edge case ---
        # When K=1, there's no other theme to compute s_k against.
        # Return pure cohesion (penalty = 1.0).
        if K == 1:
            return cohesion_list[0]

        # --- Step 3: Compute s_k for each theme ---
        # s_k = max_{j!=k} cos(mu_k, mu_j)
        s_k_list = []
        for i in range(K):
            max_sim = -1.0
            for j in range(K):
                if i == j:
                    continue
                sim = np.dot(centroids[i], centroids[j]) / (
                    np.linalg.norm(centroids[i]) * np.linalg.norm(centroids[j]) + 1e-9
                )
                max_sim = max(max_sim, sim)
            s_k_list.append(max_sim)

        # --- Step 4: Compute robust statistics ---
        # m = median({s_k}), sigma = MAD + epsilon
        s_k_arr = np.array(s_k_list)
        m = np.median(s_k_arr)
        sigma = np.median(np.abs(s_k_arr - m)) + 1e-6  # MAD + epsilon

        # --- Step 5: Compute SemScore ---
        # SemScore = 1/K * Sum( Cohesion_k * g(s_k) )
        final_score = 0.0
        for k in range(K):
            # g(s_k) = exp( -(s_k - m)^2 / (2*sigma^2) )
            penalty = np.exp(-((s_k_list[k] - m) ** 2) / (2 * sigma**2))
            final_score += cohesion_list[k] * penalty

        return final_score / K

    async def _update_knn_graph(self, affected_theme_ids: List[str]):
        """
        Update kNN graph edges for themes and semantics.
        Maintains top-k similarity edges for efficient traversal during retrieval.

        Paper: "kNN graph for high-level navigation. To support efficient
        retrieval without quadratic maintenance, we maintain a k-NN graph
        among theme and semantic nodes."
        """
        K_NEIGHBORS = self.K_NEIGHBORS
        MAX_KNN_SEMANTICS = self.MAX_KNN_SEMANTICS

        # Update Theme-level kNN edges
        all_themes = self.store.get_all_themes_embeddings()
        theme_embeddings = {t["id"]: np.array(t["embedding"]) for t in all_themes}

        for tid in affected_theme_ids:
            if tid not in theme_embeddings:
                continue

            theme_emb = theme_embeddings[tid]

            # Compute similarities to all other themes
            similarities = []
            for other_id, other_emb in theme_embeddings.items():
                if other_id == tid:
                    continue
                sim = np.dot(theme_emb, other_emb) / (
                    np.linalg.norm(theme_emb) * np.linalg.norm(other_emb) + 1e-9
                )
                similarities.append((other_id, float(sim)))

            # Keep top-k
            similarities.sort(key=lambda x: x[1], reverse=True)
            top_k = similarities[:K_NEIGHBORS]

            # Update edges in graph
            for neighbor_id, score in top_k:
                self.store.update_similarity_edge(tid, neighbor_id, "Theme", score)

        # Update Semantic-level kNN edges for semantics in affected themes.
        # Gather ALL semantics once (not per-semantic) to avoid O(m*n) per iteration.
        # Pagination: if more than MAX_KNN_SEMANTICS semantics exist, sample.
        all_semantics_query = self.store.execute_cypher(
            "MATCH (s:Semantic) RETURN s.id as id, s.embedding as embedding"
        )
        all_semantics_map = {s["id"]: np.array(s["embedding"]) for s in all_semantics_query}

        for tid in affected_theme_ids:
            semantics = self.store.get_semantics_in_theme(tid)
            if not semantics:
                continue

            sem_embeddings = {s["id"]: np.array(s["embedding"]) for s in semantics}

            for sid, sem_emb in sem_embeddings.items():
                # Find top-k similar semantics across ALL themes (not just within theme)
                # This enables cross-theme navigation
                similarities = []
                for other_id, other_emb in all_semantics_map.items():
                    if other_id == sid:
                        continue
                    sim = np.dot(sem_emb, other_emb) / (
                        np.linalg.norm(sem_emb) * np.linalg.norm(other_emb) + 1e-9
                    )
                    similarities.append((other_id, float(sim)))

                similarities.sort(key=lambda x: x[1], reverse=True)
                top_k = similarities[:K_NEIGHBORS]

                for neighbor_id, score in top_k:
                    self.store.update_similarity_edge(sid, neighbor_id, "Semantic", score)

        logger.debug(f"Updated kNN graph for {len(affected_theme_ids)} themes")


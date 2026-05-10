"""
xMemory Visualization Web Application.
A mind-map style visualization of the graph database.
"""

import os
from pathlib import Path
from flask import Flask, render_template, jsonify, request
from loguru import logger

from nestorbot.xmemory.graph_store import GraphStore


def create_app():
    app = Flask(__name__, 
                template_folder="templates",
                static_folder="static")
    
    app.config['JSON_AS_ASCII'] = False
    
    @app.route('/')
    def index():
        """Main visualization page."""
        return render_template('index.html')
    
    @app.route('/api/graph')
    def get_graph():
        """
        Get the full graph data for visualization.
        Returns: themes -> semantics -> episodes hierarchy with relationships.
        """
        from loguru import logger
        import traceback
        
        try:
            store = GraphStore()
            graph_data = {
                "nodes": [],
                "links": [],
                "stats": {}
            }
            
            # Debug: Get raw node counts first
            all_counts = store.execute_cypher("""
                MATCH (n) 
                RETURN labels(n)[0] as label, count(n) as count
            """)
            logger.info(f"[GraphViz] Raw node counts: {all_counts}")
            
            # Get all themes
            themes = store.execute_cypher("""
                MATCH (t:Theme) 
                RETURN t.id as id, t.title as title, t.embedding as embedding
            """)
            logger.info(f"[GraphViz] Found {len(themes)} themes: {[t['title'] for t in themes]}")
            
            # Get all semantics with their theme relationships
            semantics = store.execute_cypher("""
                MATCH (t:Theme)-[:CONTAINS]->(s:Semantic)
                RETURN s.id as id, s.content as content, s.embedding as embedding,
                       t.id as theme_id, t.title as theme_title
            """)
            logger.info(f"[GraphViz] Found {len(semantics)} semantics")
            
            # Get all episodes
            episodes = store.execute_cypher("""
                MATCH (e:Episode) 
                RETURN e.id as id, e.summary as summary, e.timestamp as timestamp
            """)
            logger.info(f"[GraphViz] Found {len(episodes)} episodes")
            
            # Build episode -> semantics relationships
            episode_semantics = store.execute_cypher("""
                MATCH (s:Semantic)-[:DERIVED_FROM]->(e:Episode)
                RETURN e.id as episode_id, s.id as semantic_id
            """)
            logger.info(f"[GraphViz] Found {len(episode_semantics)} semantic->episode relationships")
            
            # Build episode -> semantics relationships
            episode_semantics = store.execute_cypher("""
                MATCH (s:Semantic)-[:DERIVED_FROM]->(e:Episode)
                RETURN e.id as episode_id, s.id as semantic_id
            """)
            
            # Create episode -> semantic mapping
            ep_to_sems = {}
            for rel in episode_semantics:
                ep_id = rel['episode_id']
                if ep_id not in ep_to_sems:
                    ep_to_sems[ep_id] = []
                ep_to_sems[ep_id].append(rel['semantic_id'])
            
            # Build nodes
            node_id_map = {}  # original_id -> node index
            
            # Theme nodes (center/top level)
            for i, t in enumerate(themes):
                node_id_map[f"theme_{t['id']}"] = len(graph_data["nodes"])
                graph_data["nodes"].append({
                    "id": f"theme_{t['id']}",
                    "type": "theme",
                    "name": t['title'],
                    "level": 0
                })
            
            # Semantic nodes (middle level)
            for i, s in enumerate(semantics):
                node_id_map[f"semantic_{s['id']}"] = len(graph_data["nodes"])
                theme_node_id = f"theme_{s['theme_id']}" if s.get('theme_id') else None
                graph_data["nodes"].append({
                    "id": f"semantic_{s['id']}",
                    "type": "semantic",
                    "name": s['content'][:100] + ("..." if len(s['content']) > 100 else ""),
                    "full_content": s['content'],
                    "parent": theme_node_id,
                    "level": 1
                })
            
            # Episode nodes (bottom level)
            for i, e in enumerate(episodes):
                node_id_map[f"episode_{e['id']}"] = len(graph_data["nodes"])
                graph_data["nodes"].append({
                    "id": f"episode_{e['id']}",
                    "type": "episode",
                    "name": e['summary'][:80] + ("..." if len(e['summary']) > 80 else ""),
                    "full_summary": e['summary'],
                    "timestamp": e.get('timestamp', ''),
                    "level": 2
                })
            
            # Build links
            # Theme -> Semantic (CONTAINS)
            for s in semantics:
                if s.get('theme_id'):
                    source = node_id_map.get(f"theme_{s['theme_id']}")
                    target = node_id_map.get(f"semantic_{s['id']}")
                    if source is not None and target is not None:
                        graph_data["links"].append({
                            "source": source,
                            "target": target,
                            "type": "contains"
                        })
            
            # Semantic -> Episode (DERIVED_FROM)
            for ep_id, sem_ids in ep_to_sems.items():
                for sem_id in sem_ids:
                    source = node_id_map.get(f"semantic_{sem_id}")
                    target = node_id_map.get(f"episode_{ep_id}")
                    if source is not None and target is not None:
                        graph_data["links"].append({
                            "source": source,
                            "target": target,
                            "type": "derived_from"
                        })
            
            # Stats
            graph_data["stats"] = {
                "themes": len(themes),
                "semantics": len(semantics),
                "episodes": len(episodes)
            }
            
            store.close()
            return jsonify(graph_data)
            
        except Exception as e:
            logger.error(f"Error fetching graph: {e}")
            return jsonify({"error": str(e)}), 500
    
    @app.route('/api/episode/<episode_id>')
    def get_episode_detail(episode_id):
        """Get original messages for an episode."""
        try:
            store = GraphStore()
            messages = store.get_episode_messages(episode_id)
            store.close()
            return jsonify({"messages": messages})
        except Exception as e:
            return jsonify({"error": str(e)}), 500
    
    @app.route('/api/semantic/<semantic_id>')
    def get_semantic_detail(semantic_id):
        """Get semantic detail and its associated episode."""
        try:
            store = GraphStore()
            
            # Get semantic content
            result = store.execute_cypher("""
                MATCH (s:Semantic {id: $sid})
                RETURN s.content as content
            """, {"sid": semantic_id})
            
            # Get episode it belongs to
            episode = store.execute_cypher("""
                MATCH (s:Semantic {id: $sid})-[:DERIVED_FROM]->(e:Episode)
                RETURN e.id as id, e.summary as summary, e.timestamp as timestamp
            """, {"sid": semantic_id})
            
            store.close()
            
            return jsonify({
                "content": result[0]['content'] if result else None,
                "episode": episode[0] if episode else None
            })
        except Exception as e:
            return jsonify({"error": str(e)}), 500
    
    @app.route('/api/search')
    def search():
        """Search nodes by keyword."""
        keyword = request.args.get('q', '').lower()
        if not keyword:
            return jsonify({"results": []})
        
        try:
            store = GraphStore()
            
            # Search in themes
            themes = store.execute_cypher("""
                MATCH (t:Theme) 
                WHERE toLower(t.title) CONTAINS $keyword
                RETURN 'theme' as type, t.id as id, t.title as name
            """, {"keyword": keyword})
            
            # Search in semantics
            semantics = store.execute_cypher("""
                MATCH (s:Semantic)
                WHERE toLower(s.content) CONTAINS $keyword
                RETURN 'semantic' as type, s.id as id, s.content as name
            """, {"keyword": keyword})
            
            # Search in episodes
            episodes = store.execute_cypher("""
                MATCH (e:Episode)
                WHERE toLower(e.summary) CONTAINS $keyword
                RETURN 'episode' as type, e.id as id, e.summary as name
            """, {"keyword": keyword})
            
            store.close()
            
            return jsonify({
                "results": themes + semantics + episodes
            })
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.route('/api/debug')
    def debug_graph():
        """Debug endpoint to see raw graph structure."""
        try:
            store = GraphStore()
            
            # Get all nodes with labels
            all_nodes = store.execute_cypher("MATCH (n) RETURN n")
            
            # Get all relationships
            all_rels = store.execute_cypher("MATCH (a)-[r]->(b) RETURN type(r) as type, labels(a)[0] as from_type, labels(b)[0] as to_type, count(*) as count")
            
            store.close()
            
            return jsonify({
                "total_nodes": len(all_nodes),
                "relationships": all_rels,
                "sample_nodes": all_nodes[:5]  # First 5 nodes for inspection
            })
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    return app


if __name__ == '__main__':
    app = create_app()
    app.run(host='0.0.0.0', port=5000, debug=True)

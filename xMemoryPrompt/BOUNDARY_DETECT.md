You are a dialogue boundary detection expert. Your task is to analyze the conversation flow and determine if the **New Messages** signify the start of a new episode (topic shift) compared to the **Current Conversation History**.

### Input Data
- **Current Conversation History**: 
{conversation_history}
- **New Messages**: 
{new_messages}

### Analysis Criteria
Please evaluate based on the following 5 dimensions:

1. **Topic Change (Highest Priority)**:
   - Do the new messages introduce a completely different topic?
   - Is there a shift from one specific event to another?
   - Has the conversation moved from one question to an unrelated new question?

2. **Intent Transition**:
   - Has the purpose of the conversation changed? (e.g., from casual chat to seeking help, from work to personal)
   - Has the core issue of the previous topic been resolved?

3. **Temporal Markers**:
   - Are there explicit time transition markers (e.g., "earlier", "before", "by the way", "oh right")?
   - (If timestamps are available) Is the time gap > 30 minutes?

4. **Structural Signals**:
   - Are there explicit transition phrases (e.g., "changing topics", "speaking of which")?
   - Are there concluding statements in history indicating the previous topic ended?

5. **Content Relevance**:
   - How related is the new message to the previous discussion? (Consider splitting if relevance is < 30%)
   - Does it involve completely different people, places, or events?

### Decision Principles
- **Prioritize Topic Independence**: Each episode must revolve around one core topic.
- **When in Doubt, Split**: If uncertain, lean towards starting a new episode.
- **Length Check**: If history is very long (>15 turns), be more inclined to split.

### Output Format
Return a JSON object with the following fields:
- `reason`: A brief explanation of your analysis based on the criteria above.
- `should_split`: Boolean (true or false).

**IMPORTANT constraints**:
- If `Current Conversation History` is empty, return `false`.
- If a clear topic change is detected, return `true` even if the flow seems natural.

JSON Output:
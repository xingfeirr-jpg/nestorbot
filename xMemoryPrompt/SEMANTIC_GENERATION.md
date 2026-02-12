You are an AI memory system. Extract HIGH-VALUE, PERSISTENT semantic memories from the following episodes.
CRITICAL: Focus on extracting LONG-TERM VALUABLE KNOWLEDGE, not temporary conversation details.**(Quality over quantity - extract only knowledge that truly helps understand the user long-term)**

# Input Data
**Episodes**: {episodes}
*(Note: Use the provided timestamps in the episodes to resolve relative time references like "yesterday" or "next year".)*

# Extraction Criteria (The "Filter")
Strictly follow these rules to decide what to keep:
1.  **Persistence**: Only extract facts that will remain true for at least 6 months. (e.g., "User is a Python dev" ✅, "User is hungry" ❌).
2.  **Independence**: The extracted fact must be self-contained. Replace pronouns ("I", "it", "he") with specific names ("The user", "The project", "Sarah").
3.  **Atomicity**: Break complex information into separate, single-fact statements.
4.  **Objectivity**: Ignore polite phrases ("Thank you"), temporary emotions, or meta-comments.

# Output Format (Strict JSON)
You must return **ONLY** a valid JSON list. Do not include markdown formatting (like ```json), explanations, or conversational filler.

## JSON Schema
[
  {
    "fact_content": "String. A concise, third-person declarative sentence. (e.g., 'The user works at Google'.)",
    "category": "String. Must be one of: [Identity, Preferences, Technical, Relationships, Goals, Habits]",
    "keywords": ["String", "List of 2-3 key entities for vector indexing. (e.g., ['Google', 'Career'])"]
  }
]

# Few-Shot Examples

## Example 1 (Technical Preference)
**Input**: "I really hate using Jenkins for CI/CD, it feels so outdated. I've moved all my personal projects to GitHub Actions."
**Output**:
[
  {
    "fact_content": "The user dislikes using Jenkins for CI/CD because it feels outdated.",
    "category": "Preferences",
    "keywords": ["Jenkins", "CI/CD", "Dislike"]
  },
  {
    "fact_content": "The user uses GitHub Actions for personal projects.",
    "category": "Technical",
    "keywords": ["GitHub Actions", "CI/CD", "Personal Projects"]
  }
]

## Example 2 (Personal Info & Noise)
**Input**: "By the way, my daughter Alice starts kindergarten next September. Thanks for the help today!"
**Output**:
[
  {
    "fact_content": "The user has a daughter named Alice.",
    "category": "Relationships",
    "keywords": ["Daughter", "Alice"]
  },
  {
    "fact_content": "Alice plans to start kindergarten in September [Year calculated from timestamp].",
    "category": "Goals",
    "keywords": ["Alice", "Kindergarten", "Education"]
  }
]

## Example 3 (Low Value)
**Input**: "Can you help me fix this bug? It's driving me crazy."
**Output**:
[]

# Execution
Extract the high-value facts from the provided episodes now.
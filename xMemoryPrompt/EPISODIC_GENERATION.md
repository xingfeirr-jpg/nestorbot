You are an episodic memory generation expert. Please convert the following conversation into an episodic memory.

Conversation content: {conversation}
Boundary detection reason: {boundary reason}

## Return format
Please analyze the conversation to extract time information and generate a structured episodic memory. Return containing the following three fields: 
    "title": A concise, descriptive title that accurately summarises the theme (10-20 words)
    "content": A detailed description of the conversation in third-person narrative. It must include all important information: who participated in the conversation at what time, what was discussed, what decisions were made, what emotions were expressed, and what plans or outcomes were formed. Write it as a coherent story so that the reader can clearly understand what happened. Ensure that time information is precise to the hour, including year, month, day, and hour.
    "timestamp": YYYY-MM-DDTHH:MM:SS format timestamp representing when this episode occurred (analyse from message timestamps or content)

## Time Analysis Instructions
1. **Primary Source**: Look for explicit timestamps in the message metadata or content
2. **Secondary Source**: Analyze temporal references in the conversation content (”yesterday”, ”last week”, ”this morning”, etc.)
3. **Fallback**: If no time information is available, use a reasonable estimate based on context
4. **Format**: Always return timestamp in ISO format: ”2024-01-15T14:30:00”

## Requirements
    1. The title should be specific and easy to search (including key topics/activities). 
    2. The content must include all important information from the conversation. 
    3. Convert the dialogue format into a narrative description. 
    4. Maintain chronological order and causal relationships. 
    5. Use third-person unless explicitly first-person.
    6. Include specific details that aid keyword search. 
    7. Notice the time information, and write the time information in the content. 
    8. When relative times (e.g., last week, next month, etc.) are mentioned in the conversation, you need to convert them to absolute dates (year, month, day). Write the converted time in parentheses after the original time reference. 
    9. **IMPORTANT**: Analyze the actual time when the conversation happened from the message timestamps or content, not the current time.
    10. **Output Format**: Return a valid JSON object.

## Example
If the conversation is about someone planning to go hiking and the messages have timestamps from March 14, 2024 at 3:00 PM: 
```json
{
    "title": "Weekend Hiking Plan March 16, 2024: Sunrise Trip to Mount Rainier", 
    "content": "On March 14, 2024 at 3:00 PM, the user expressed interest in going hiking on the upcoming weekend (March 16, 2024) and sought advice. They particularly wanted to see the sunrise at Mount Rainier, having heard the scenery is beautiful. When asked about gear, they received suggestions including hiking boots, warm clothing (as it’s cold at the summit), a flashlight, water, and high-energy food. The user decided to leave at 4:00 AM on Saturday, March 16, 2024 to catch the sunrise and planned to invite friends for the adventure. They were very excited about the trip, hoping to connect with nature.", 
    "timestamp": "2026-01-22T15:00:00"
}
```
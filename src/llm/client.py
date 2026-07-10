import logging
import time
from typing import List, Dict, Any, Tuple
from openai import AsyncOpenAI
from src.config import settings
from src.llm.grammar import RegulationAnswer, parse_and_validate_json, get_constrained_json_schema

logger = logging.getLogger(__name__)

# Initialize the async OpenAI-compatible client
def get_llm_client() -> AsyncOpenAI:
    # Use dummy api_key if provider is Ollama since Ollama doesn't authenticate
    api_key = settings.LLM_API_KEY if settings.LLM_API_KEY else "ollama"
    return AsyncOpenAI(
        api_key=api_key,
        base_url=settings.LLM_API_BASE
    )

async def generate_compliance_answer(
    query: str,
    context_chunks: List[Dict[str, Any]]
) -> Tuple[RegulationAnswer, int]:
    """
    Formulates a prompt with the user query and retrieved context chunks,
    sends it to the LLM backend enforcing JSON, and parses the structured response.
    
    Returns a tuple of (RegulationAnswer, latency_ms).
    """
    client = get_llm_client()
    
    # 1. Format context text
    context_str = ""
    for idx, chunk in enumerate(context_chunks):
        meta = chunk.get("metadata", {})
        reg_name = meta.get("reg_name", "Unknown Reg")
        article = meta.get("article", "General")
        page = meta.get("page", "?")
        score = chunk.get("score", 0.0)
        
        context_str += f"[{idx + 1}] Source: {reg_name} | {article} | Page {page} | Relevance: {score:.4f}\n"
        context_str += f"Content: {chunk['text']}\n\n"
        
    if not context_str:
        context_str = "No relevant context found in regulation databases.\n"

    # Get target json schema structure to show LLM
    json_schema = get_constrained_json_schema()
    
    # 2. Build system instructions
    system_prompt = f"""You are an expert compliance officer and financial regulation analyst.
Your task is to synthesize an answer to the user's query using ONLY the provided regulatory context snippets.

Constraints:
1. You must answer based strictly on the text provided. Do not assume or extrapolate beyond the text.
2. If the context does not contain enough information to answer the query, clearly state that in the "answer" field and assign a confidence_score of 0.0.
3. You MUST format your response as a valid JSON object matching the JSON Schema below:

JSON Schema:
{json.dumps(json_schema, indent=2)}

Ensure all fields ("answer", "source_articles", "confidence_score", "temporal_compliance") are present in the JSON response. Do not output any conversational introduction or wrapping other than the JSON block itself.
"""

    user_prompt = f"""Context:
{context_str}

User Query: "{query}"

Analyze the context and write your structured response:
"""

    start_time = time.time()
    
    try:
        # Determine format param based on provider (Ollama / OpenAI compatible)
        # We pass response_format={"type": "json_object"} to force JSON output
        response = await client.chat.completions.create(
            model=settings.LLM_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            response_format={"type": "json_object"},
            temperature=0.0,  # Max deterministic results for compliance
            max_tokens=800
        )
        
        latency_ms = int((time.time() - start_time) * 1000)
        raw_content = response.choices[0].message.content
        logger.info(f"LLM Response received in {latency_ms}ms. Parsing response...")
        
        validated_answer = parse_and_validate_json(raw_content)
        return validated_answer, latency_ms
        
    except Exception as e:
        latency_ms = int((time.time() - start_time) * 1000)
        logger.error(f"LLM API generation failed: {e}")
        
        fallback_answer = RegulationAnswer(
            answer=f"Error communicating with LLM provider: {str(e)}",
            source_articles=[],
            confidence_score=0.0,
            temporal_compliance="Unknown (error)"
        )
        return fallback_answer, latency_ms

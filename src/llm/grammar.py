import json
import logging
from typing import List, Dict, Any
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

class RegulationAnswer(BaseModel):
    answer: str = Field(
        description="The detailed synthesized compliance answer based strictly on the provided regulation context."
    )
    source_articles: List[str] = Field(
        description="List of regulation names and articles cited (e.g. ['MiFID II Article 12', 'GDPR Article 6'])."
    )
    confidence_score: float = Field(
        description="Confidence score between 0.0 and 1.0 reflecting how fully the context answers the query."
    )
    temporal_compliance: str = Field(
        description="Summary of compliance/status during the requested temporal period (e.g. 'Allowed', 'Restricted', 'Prohibited', 'Not mentioned')."
    )

def get_constrained_json_schema() -> Dict[str, Any]:
    """Returns the JSON schema of the target Pydantic model to guide structured generation."""
    return RegulationAnswer.model_json_schema()

def parse_and_validate_json(raw_text: str) -> RegulationAnswer:
    """
    Parses LLM output text, extracts JSON block, and validates it against the schema.
    If validation fails or text is not valid JSON, returns a fallback structure to keep the system robust.
    """
    # Try parsing text directly
    cleaned_text = raw_text.strip()
    
    # Try finding JSON block in case model wrapped it in markdown code blocks: ```json ... ```
    json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned_text, re.DOTALL)
    if json_match:
        cleaned_text = json_match.group(1)
    else:
        # Fallback regex to capture anything between first { and last }
        curly_match = re.search(r"(\{.*\})", cleaned_text, re.DOTALL)
        if curly_match:
            cleaned_text = curly_match.group(1)

    try:
        data = json.loads(cleaned_text)
        return RegulationAnswer.model_validate(data)
    except Exception as e:
        logger.error(f"Failed to parse or validate LLM output as JSON: {e}. Raw: {raw_text}")
        
        # Safe fallback response object so that the API never breaks
        return RegulationAnswer(
            answer=f"Error parsing LLM response as JSON. Raw text: {raw_text}",
            source_articles=[],
            confidence_score=0.0,
            temporal_compliance="Unknown (parsing error)"
        )

# Make re importable
import re

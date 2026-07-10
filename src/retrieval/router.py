import re
from typing import List, Dict, Any, Optional

def route_query(query: str) -> Dict[str, Any]:
    """
    Analyzes the user query using high-performance regex matching to extract:
    1. The targeted regulations (mifid_ii, basel_iii, gdpr, etc.)
    2. Date/temporal constraints (pre-2024, post-2023, etc.)
    
    Returns a dictionary:
    {
        "reg_names": List[str],      # Empty means search all
        "date_filter": Dict[str, str] # e.g. {"lte": "2023-12-31"} or None
    }
    """
    query_lower = query.lower()
    
    # 1. Detect regulation names
    reg_names = []
    
    # MiFID II detection
    if re.search(r"\bmifid\b|\bmifid\s*ii\b|\bmifid\s*2\b", query_lower):
        reg_names.append("mifid_ii")
        
    # Basel III detection
    if re.search(r"\bbasel\b|\bbasel\s*iii\b|\bbasel\s*3\b", query_lower):
        reg_names.append("basel_iii")
        
    # GDPR detection
    if re.search(r"\bgdpr\b|\bgeneral\s+data\s+protection\b", query_lower):
        reg_names.append("gdpr")
        
    # 2. Detect temporal filters (pre-YYYY, post-YYYY, in YYYY, etc.)
    date_filter = None
    
    # Match "pre-YYYY" or "before YYYY"
    pre_match = re.search(r"\b(pre|before)[-_ ](\d{4})\b", query_lower)
    if pre_match:
        year = int(pre_match.group(2))
        # "pre-2024" means up to 2023-12-31
        date_filter = {"lte": f"{year - 1}-12-31"}
        
    # Match "post-YYYY" or "after YYYY"
    if not date_filter:
        post_match = re.search(r"\b(post|after)[-_ ](\d{4})\b", query_lower)
        if post_match:
            year = int(post_match.group(2))
            # "after 2023" means starting 2024-01-01
            date_filter = {"gte": f"{year + 1}-01-01"}
            
    # Match "in YYYY" or "during YYYY"
    if not date_filter:
        in_match = re.search(r"\b(in|during)[-_ ](\d{4})\b", query_lower)
        if in_match:
            year = int(in_match.group(2))
            date_filter = {
                "gte": f"{year}-01-01",
                "lte": f"{year}-12-31"
            }
            
    return {
        "reg_names": reg_names,
        "date_filter": date_filter
    }

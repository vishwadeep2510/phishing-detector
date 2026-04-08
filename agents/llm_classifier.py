import os
import json
import re
from groq import Groq
from dotenv import load_dotenv

load_dotenv()


MODELS = {
    "llama4-scout":  "meta-llama/llama-4-scout-17b-16e-instruct",
    "deepseek-r1":   "deepseek-r1-distill-llama-70b",
    "mistral-saba":  "mistral-saba-24b",
    "gemma2-9b":     "gemma2-9b-it",
}

SYSTEM_PROMPT = """You are a cybersecurity expert specialized in phishing email detection.
Your task is to analyze emails and determine if they are phishing or legitimate.
You must respond ONLY with a valid JSON object — no explanation, no markdown, no extra text.
The JSON must follow the exact schema provided in each request."""


def build_prompt(email: dict,
                 rag_context: list[dict] = None,
                 threat_intel: dict = None) -> str:
    """
    Implements Equation 15 from the paper:
    P(e_query, C_context, T(e_query)) = concat(r, c1, c2, c3, o)

    Builds the full classification prompt with:
      c1 = email content
      c2 = RAG context (similar legitimate emails)
      c3 = threat intelligence summary
      o  = output schema
    """
    lines = []

    
    lines.append("=== EMAIL TO CLASSIFY ===")
    lines.append(f"Subject : {email.get('subject', 'N/A')}")
    lines.append(f"Sender  : {email.get('sender',  'N/A')}")
    lines.append(f"Body    : {email.get('body',    'N/A')[:800]}")
    lines.append("")

    
    if rag_context:
        lines.append("=== USER'S SIMILAR LEGITIMATE EMAILS (context) ===")
        lines.append("These are real emails this user normally receives.")
        lines.append("Use them to judge whether the email above fits")
        lines.append("this user's normal communication patterns.")
        lines.append("")
        for i, ctx_email in enumerate(rag_context[:5], 1):
            lines.append(f"Legitimate email {i}:")
            lines.append(f"  Subject : {ctx_email.get('subject', '')}")
            lines.append(f"  Sender  : {ctx_email.get('sender',  '')}")
            body_preview = ctx_email.get('body', '')[:200]
            lines.append(f"  Body    : {body_preview}")
            lines.append("")
    else:
        lines.append("=== RAG CONTEXT ===")
        lines.append("No historical context available — classify based on")
        lines.append("email content and threat intelligence alone.")
        lines.append("")

   
    if threat_intel:
        lines.append("=== THREAT INTELLIGENCE ===")
        lines.append(threat_intel.get("summary", "No threat data available."))
        lines.append("")

    
    lines.append("=== YOUR RESPONSE (JSON only, no other text) ===")
    lines.append("""{
  "classification": "phishing" or "legitimate",
  "phishing_score": integer from 0 (safe) to 10 (definitely phishing),
  "risk_level": "low" or "medium" or "high",
  "social_engineering_elements": ["list", "of", "tactics", "found"],
  "recommended_action": "brief action for the user",
  "reasoning": "2-3 sentences explaining your decision"
}""")

    return "\n".join(lines)


def parse_llm_response(raw_response: str) -> dict:
    """
    Robustly parse JSON from LLM output.
    Handles cases where the model adds extra text around the JSON.
    """
    
    try:
        return json.loads(raw_response.strip())
    except json.JSONDecodeError:
        pass

    
    json_match = re.search(r'\{.*\}', raw_response, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group())
        except json.JSONDecodeError:
            pass

    
    return {
        "classification": "unknown",
        "phishing_score": -1,
        "risk_level": "unknown",
        "social_engineering_elements": [],
        "recommended_action": "Manual review required",
        "reasoning": f"Parse error. Raw: {raw_response[:200]}"
    }


def classify_email(email: dict,
                   rag_context: list[dict] = None,
                   threat_intel: dict = None,
                   model_key: str = "llama4-scout",
                   temperature: float = 0.2) -> dict:
    """
    Classify a single email using the LLM.

    Args:
        email       : preprocessed email dict
        rag_context : list of similar legitimate emails (from FAISS)
        threat_intel: threat intelligence dict (from VirusTotal)
        model_key   : one of the 4 keys in MODELS dict
        temperature : 0.2 = deterministic (matches paper)

    Returns:
        dict with classification, score, reasoning, plus metadata
    """
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    model_id = MODELS.get(model_key, MODELS["llama4-scout"])

    prompt = build_prompt(email, rag_context, threat_intel)

    try:
        response = client.chat.completions.create(
            model=model_id,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": prompt}
            ],
            temperature=temperature,
            max_tokens=1000,
        )
        raw = response.choices[0].message.content
        result = parse_llm_response(raw)

    except Exception as e:
        result = {
            "classification": "error",
            "phishing_score": -1,
            "risk_level": "unknown",
            "social_engineering_elements": [],
            "recommended_action": "API error — retry",
            "reasoning": str(e)
        }

    # Attach metadata for evaluation
    result["model_used"]    = model_key
    result["used_rag"]      = rag_context is not None and len(rag_context) > 0
    result["used_threat"]   = threat_intel is not None and threat_intel.get("vt_available", False)
    result["email_subject"] = email.get("subject", "")

    return result
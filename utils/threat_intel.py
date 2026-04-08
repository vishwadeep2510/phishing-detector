# utils/threat_intel.py
# Implements Section III-B-1: Threat Intelligence via VirusTotal
# Equations 10-13: domain/URL extraction and multi-engine analysis

import os
import re
import time
import requests
from urllib.parse import urlparse


def extract_urls(text: str) -> list[str]:
    """Extract all URLs from email body text."""
    url_pattern = r'https?://[^\s<>"{}|\\^`\[\]]+'
    return re.findall(url_pattern, text)


def extract_domain(email_address: str) -> str:
    """Extract domain from sender email address."""
    if "@" in email_address:
        return email_address.split("@")[-1].strip().lower()
    return ""


def extract_url_domains(urls: list[str]) -> list[str]:
    """Extract unique domains from a list of URLs."""
    domains = set()
    for url in urls:
        try:
            domain = urlparse(url).netloc
            if domain:
                domains.add(domain.lower())
        except Exception:
            continue
    return list(domains)


def check_domain_virustotal(domain: str, api_key: str) -> dict:
    """
    Query VirusTotal for a domain reputation.
    Returns a summary dict with harm/suspicious/malicious counts.
    """
    if not domain or not api_key:
        return {}

    headers = {"x-apikey": api_key}
    url = f"https://www.virustotal.com/api/v3/domains/{domain}"

    try:
        response = requests.get(url, headers=headers, timeout=10)
        if response.status_code == 200:
            data = response.json()
            stats = (data.get("data", {})
                        .get("attributes", {})
                        .get("last_analysis_stats", {}))
            reputation = (data.get("data", {})
                             .get("attributes", {})
                             .get("reputation", 0))
            return {
                "domain": domain,
                "malicious": stats.get("malicious", 0),
                "suspicious": stats.get("suspicious", 0),
                "harmless": stats.get("harmless", 0),
                "reputation": reputation
            }
        elif response.status_code == 429:
            print(f"  VT rate limit hit — waiting 15s...")
            time.sleep(15)
            return {"domain": domain, "error": "rate_limited"}
        else:
            return {"domain": domain, "error": f"status_{response.status_code}"}
    except Exception as e:
        return {"domain": domain, "error": str(e)}


def get_threat_intelligence(email: dict,
                            api_key: str = None) -> dict:
    """
    Full threat intelligence enrichment for an email.
    Extracts domains/URLs and queries VirusTotal.

    Returns a structured threat report dict.
    If no API key, returns a graceful fallback.
    """
    api_key = api_key or os.getenv("VIRUSTOTAL_API_KEY")

    # Extract indicators
    sender_domain = extract_domain(email.get("sender", ""))
    body_urls     = extract_urls(email.get("body", ""))
    url_domains   = extract_url_domains(body_urls)

    # Graceful fallback if no API key
    if not api_key or api_key == "your_vt_key_here":
        return {
            "sender_domain": sender_domain,
            "urls_found": len(body_urls),
            "url_domains": url_domains,
            "vt_available": False,
            "summary": (
                f"Sender domain: {sender_domain}. "
                f"URLs found: {len(body_urls)}. "
                f"URL domains: {', '.join(url_domains[:5]) if url_domains else 'none'}."
            )
        }

    # Query VirusTotal for sender domain + up to 3 URL domains
    # (limit to 3 to stay within free tier rate limits)
    domains_to_check = list({sender_domain} |
                             set(url_domains[:2]))
    domains_to_check = [d for d in domains_to_check if d]

    vt_results = []
    for domain in domains_to_check:
        result = check_domain_virustotal(domain, api_key)
        vt_results.append(result)
        time.sleep(0.25)   # respect 4 req/min free tier

    # Build human-readable summary for the LLM prompt
    threat_lines = []
    total_malicious = 0
    for r in vt_results:
        if "error" not in r:
            mal = r.get("malicious", 0)
            sus = r.get("suspicious", 0)
            total_malicious += mal
            threat_lines.append(
                f"  {r['domain']}: {mal} malicious, "
                f"{sus} suspicious engines"
            )

    summary = (
        f"Sender domain: {sender_domain}. "
        f"URLs found: {len(body_urls)}. "
        f"VirusTotal results:\n" +
        ("\n".join(threat_lines) if threat_lines else "  No results.")
    )

    return {
        "sender_domain": sender_domain,
        "urls_found": len(body_urls),
        "url_domains": url_domains,
        "vt_results": vt_results,
        "total_malicious_flags": total_malicious,
        "vt_available": True,
        "summary": summary
    }
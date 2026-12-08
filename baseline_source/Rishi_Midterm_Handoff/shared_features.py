"""Shared, offline URL features for Advay's LR and Rishi's random forest.

Input: pandas Series of canonical_url strings. Output: numerical DataFrame.
No label, row ID, domain identity, or split metadata is used as a feature.
"""

import ipaddress
import re
import string
from urllib.parse import urlsplit

import pandas as pd
import tldextract

_EXTRACT = tldextract.TLDExtract(
    suffix_list_urls=(), include_psl_private_domains=True, cache_dir=None
)


def _one(url, remove_scheme):
    parts = urlsplit(str(url))
    host = parts.hostname or ""
    text = str(url).split("://", 1)[-1] if remove_scheme else str(url)
    size = max(len(text), 1)
    try:
        ipaddress.ip_address(host)
        is_ip = 1
    except ValueError:
        is_ip = 0
    subdomain = "" if is_ip else _EXTRACT(host).subdomain
    result = {
        "url_length": len(text),
        "host_length": len(host),
        "path_length": len(parts.path),
        "query_length": len(parts.query),
        "digit_ratio": sum(c.isdigit() for c in text) / size,
        "punctuation_ratio": sum(c in string.punctuation for c in text) / size,
        "dot_count": text.count("."),
        "hyphen_count": text.count("-"),
        "subdomain_count": len(subdomain.split(".")) if subdomain else 0,
        "percent_encoded_count": len(re.findall(r"%[0-9a-fA-F]{2}", text)),
        "is_ip_host": is_ip,
    }
    if not remove_scheme:
        result["is_https"] = int(parts.scheme.lower() == "https")
    return result


def make_features(urls, remove_scheme=False):
    """Use remove_scheme=True to recompute all features without scheme cues.

    The flag drops is_https and excludes the scheme from text-derived lengths,
    ratios, and counts. The same setting must be used for training and dev.
    """
    return pd.DataFrame([_one(u, remove_scheme) for u in urls], index=urls.index)

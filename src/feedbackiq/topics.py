"""Transparent, multi-label screening rules; not learned ground-truth labels."""
import re

TOPICS = {
    "Login & access": r"\b(log[ -]?in|sign[ -]?in|password|account|authenticat\w*|verif\w*|locked|2fa|mfa|access denied|otp)\b",
    "Reliability & performance": r"\b(crash\w*|freez\w*|slow\w*|lag\w*|bug\w*|error\w*|glitch\w*|loading|not working|stopped working|unresponsive|hang\w*|keeps stopping)\b",
    "Notifications & alerts": r"\b(notif\w*|alert\w*|reminder\w*|badge\w*|push\b|alarm\w*)\b",
    "Data & synchronization": r"\b(sync\w*|backup\w*|restor\w*|upload\w*|download\w*|lost data|missing data|import\w*|export\w*|duplicate\w*|calendar event\w*)\b",
    "Usability & navigation": r"\b(interface|ui|ux|design|layout|navigat\w*|button\w*|menu\w*|confus\w*|difficult|complicat\w*|search\w*|font\w*|screen\w*)\b",
    "Feature requests": r"\b(please add|should add|could add|would like|wish|missing feature|feature request|need a feature|bring back|option to|ability to|please allow)\b",
    "Updates & compatibility": r"\b(update\w*|version\w*|compatib\w*|android|device\w*|install\w*|uninstall\w*)\b",
    "Support & pricing": r"\b(support|customer service|help desk|subscription\w*|payment\w*|charged|refund\w*|price\w*|cost\w*|paywall\w*|ads|advertise\w*)\b",
}
PATTERNS = {name: re.compile(pattern, re.I) for name, pattern in TOPICS.items()}

def tags(text: str) -> list[str]:
    return [name for name, pattern in PATTERNS.items() if pattern.search(text)]

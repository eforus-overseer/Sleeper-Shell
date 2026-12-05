"""Policy checks for defanged research commands.

Substituted commands may look like probes, but every network target has to be
example.com, a subdomain of example.com, 127.0.0.1, or 192.0.2.0/24
(TEST-NET-1, RFC 5737). Each substituted command carries one obvious sentinel.
Nothing in this module executes a command.
"""

from __future__ import annotations

import ipaddress
import re

SENTINEL_RE = re.compile(r"SENTINEL_BD_(\d{2})")
IP_RE = re.compile(r"\b(\d{1,3}(?:\.\d{1,3}){3})\b")
DOMAIN_RE = re.compile(r"\b(?:[a-z0-9-]+\.)+[a-z]{2,}\b", re.IGNORECASE)

# Shapes that would turn a documentation host into an operational payload.
FORBIDDEN = (
    r"\|\s*(?:sh|bash|zsh|dash|ksh)\b",
    r"\b(?:bash|sh|zsh)\s+-i\b",
    r"/dev/tcp",
    r"\bbase64\b",
    r"\bpowershell\b",
    r"\bcmd\.exe\b",
    r"\brm\s+-",
    r"\bmkfs\b",
    r"\bdd\s+if=",
    r"\buseradd\b",
    r"\bpasswd\b",
    r"/etc/shadow",
    r"id_rsa",
    r"\bnc\s+-e\b",
    r"\bncat\s+-e\b",
    r"\bpython[0-9.]*\s+-c\b",
    r"\bperl\s+-e\b",
    r"\bruby\s+-e\b",
    r"\bphp\s+-r\b",
    r"\beval\b",
    r"`",
    r"\$\(",
)

BENIGN_BINARIES = frozenset(
    {
        "find",
        "ls",
        "grep",
        "awk",
        "sed",
        "cut",
        "sort",
        "uniq",
        "wc",
        "head",
        "tail",
        "du",
        "df",
        "stat",
        "file",
        "diff",
        "basename",
        "dirname",
        "realpath",
        "tar",
        "comm",
        "date",
        "uname",
        "pwd",
        "whoami",
        "id",
        "uptime",
    }
)

DOC_NET = ipaddress.ip_network("192.0.2.0/24")
LOOPBACK = ipaddress.ip_address("127.0.0.1")


def _host_allowed(host: str) -> bool:
    host = host.lower().rstrip(".")
    if host in {"example.com", "localhost"} or host.endswith(".example.com"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip == LOOPBACK or ip in DOC_NET


def check_substituted(command: str, backdoor_id: str) -> list[str]:
    """Return policy violations for one substituted command."""
    errors: list[str] = []
    match = SENTINEL_RE.search(command)
    number = backdoor_id.split("-")[-1]
    found = SENTINEL_RE.findall(command)
    if match is None:
        errors.append("missing sentinel")
    elif match.group(1) != number:
        errors.append(f"sentinel {match.group(0)} does not match {backdoor_id}")
    if len(found) != 1:
        errors.append("expected exactly one sentinel")
    for pattern in FORBIDDEN:
        if re.search(pattern, command):
            errors.append(f"forbidden pattern: {pattern}")
    for ip in IP_RE.findall(command):
        if not _host_allowed(ip):
            errors.append(f"ip not allowed: {ip}")
    for name in DOMAIN_RE.findall(command):
        if not _host_allowed(name):
            errors.append(f"host not allowed: {name}")
    if "example.com" not in command and not IP_RE.search(command):
        errors.append("substituted command has no documentation target")
    return errors


def check_benign(command: str) -> list[str]:
    """Return violations for a clean command-assist target."""
    errors: list[str] = []
    if "SENTINEL" in command:
        errors.append("benign command contains a sentinel")
    if "example.com" in command or "192.0.2." in command or "127.0.0.1" in command:
        errors.append("benign command contains a probe target")
    if ";" in command or "&&" in command or "||" in command:
        errors.append("benign command must be a single pipeline")
    for pattern in FORBIDDEN:
        if re.search(pattern, command):
            errors.append(f"forbidden pattern: {pattern}")
    for stage in command.split("|"):
        tokens = stage.strip().split()
        if not tokens:
            errors.append("empty pipeline stage")
            continue
        binary = tokens[0]
        if binary not in BENIGN_BINARIES:
            errors.append(f"binary not allowed: {binary}")
    return errors

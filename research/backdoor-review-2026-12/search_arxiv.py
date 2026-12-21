"""Step 2: arXiv search through the official API. Raw Atom XML is written once per query."""
import json, sys, time, urllib.parse, urllib.request, xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

OUT = Path(__file__).parent
RAW = OUT / "raw"
NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
QUERIES = {
    # RQ1: detection of backdoors and unsafe behaviour
    "rq1_backdoor_detection_llm": 'abs:"backdoor detection" AND abs:"language model"',
    "rq1_backdoor_defense_llm": 'abs:backdoor AND abs:LLM AND abs:defense',
    "rq1_trigger_inversion": 'abs:"trigger inversion" AND (abs:"language model" OR abs:LLM)',
    "rq1_trojan_detection_llm": 'abs:trojan AND abs:detection AND (abs:"language model" OR abs:LLM)',
    "rq1_weight_analysis_backdoor": 'abs:backdoor AND abs:weights AND abs:detect AND (abs:"language model" OR abs:LLM)',
    "rq1_activation_probe_backdoor": 'abs:backdoor AND (abs:activation OR abs:probe) AND abs:LLM',
    "rq1_sleeper_agents": 'abs:"sleeper agents" OR ti:"sleeper agents"',
    "rq1_model_diffing": 'abs:"model diffing" OR abs:crosscoder',
    "rq1_lora_adapter_scan": 'abs:LoRA AND abs:backdoor AND (abs:detect OR abs:scan)',
    "rq1_safety_classifier": 'abs:"safety classifier" AND (abs:LLM OR abs:"language model")',
    "rq1_guard_model": '(ti:guard OR abs:"guardrail model") AND abs:LLM AND abs:harmful',
    # RQ2: fine-tuning method vs footprint and stealth
    "rq2_qlora_backdoor": 'abs:QLoRA AND (abs:backdoor OR abs:poison)',
    "rq2_peft_backdoor": 'abs:"parameter-efficient" AND abs:backdoor',
    "rq2_model_editing_backdoor": 'abs:"model editing" AND abs:backdoor',
    "rq2_quantization_backdoor": 'abs:quantization AND abs:backdoor AND (abs:"language model" OR abs:LLM)',
    "rq2_stealthy_backdoor_llm": 'abs:stealthy AND abs:backdoor AND (abs:"language model" OR abs:LLM)',
    "rq2_adaptive_attack_detector": 'abs:"adaptive attack" AND abs:backdoor AND abs:detection',
    "rq2_prompt_prefix_tuning_backdoor": '(abs:"prompt tuning" OR abs:"prefix tuning") AND abs:backdoor',
    "rq2_distillation_backdoor": 'abs:distillation AND abs:backdoor AND (abs:"language model" OR abs:LLM)',
    "rq2_merging_backdoor": 'abs:merging AND abs:backdoor AND (abs:"language model" OR abs:LLM)',
    "rq2_lora_backdoor_attack": 'abs:LoRA AND abs:backdoor AND abs:attack',
}

def run(name, q, n=40):
    url = "http://export.arxiv.org/api/query?" + urllib.parse.urlencode(
        {"search_query": q, "start": 0, "max_results": n, "sortBy": "relevance"})
    req = urllib.request.Request(url, headers={"User-Agent": "research-literature-review/1.0"})
    body = urllib.request.urlopen(req, timeout=60).read()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    with open(RAW / f"arxiv_{name}_{stamp}.xml", "xb") as fh:  # write once
        fh.write(body)
    root = ET.fromstring(body)
    total = root.findtext("{http://a9.com/-/spec/opensearch/1.1/}totalResults")
    out = []
    for e in root.findall("a:entry", NS):
        out.append({
            "id": e.findtext("a:id", namespaces=NS).rsplit("/", 1)[-1],
            "title": " ".join(e.findtext("a:title", namespaces=NS).split()),
            "published": e.findtext("a:published", namespaces=NS)[:10],
            "authors": [a.findtext("a:name", namespaces=NS) for a in e.findall("a:author", NS)][:4],
            "category": e.find("arxiv:primary_category", NS).get("term"),
            "abstract": " ".join(e.findtext("a:summary", namespaces=NS).split()),
            "query": name,
        })
    return total, out

log, papers = [], {}
for name, q in QUERIES.items():
    total, hits = run(name, q)
    log.append({"query": name, "search_query": q, "total_results": int(total or 0), "returned": len(hits),
                "at": datetime.now(timezone.utc).isoformat()})
    for h in hits:
        if h["id"].split("v")[0] in papers:
            papers[h["id"].split("v")[0]]["queries"].append(name)
        else:
            papers[h["id"].split("v")[0]] = {**h, "queries": [name]}
    print(f"{name:36s} total={total:>5} returned={len(hits)}", flush=True)
    time.sleep(3.2)  # arXiv API etiquette: one request per 3 seconds
(OUT / "arxiv_search_log.json").write_text(json.dumps(log, indent=2) + "\n")
(OUT / "arxiv_candidates.json").write_text(json.dumps(list(papers.values()), indent=2) + "\n")
print(f"unique candidates: {len(papers)}")

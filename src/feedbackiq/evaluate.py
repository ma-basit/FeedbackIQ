"""Repeatable offline retrieval evaluation; optional one-call live integration smoke test."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import re
from .analytics import Warehouse, Scope
from .config import APP_IDS, DB, ROOT
from .retrieval import Retriever, serialize_evidence
from .llm import generate, LLMFailure

# Narrow relevance proxy with fixed keyword patterns. Not a human-rated RAG benchmark.
CASES = [
    ("login password authentication failure", r"\b(login|log in|password|authenticat\w*|sign in)\b"),
    ("notifications reminders alerts", r"\b(notif\w*|reminder\w*|alert\w*)\b"),
    ("calendar sync duplicate events", r"\b(sync\w*|duplicate\w*|calendar|event\w*)\b"),
    ("app crashes freezing", r"\b(crash\w*|freez\w*|glitch\w*|bug\w*)\b"),
    ("subscription fees ads", r"\b(subscription\w*|fee\w*|ads|charg\w*|price\w*)\b"),
    ("interface navigation confusing", r"\b(interface|navigat\w*|confus\w*|layout|menu\w*)\b"),
]

def evaluate(db=DB, output=None, live=False):
    w=Warehouse(db)
    scope=Scope(tuple(w.products().app_id.astype(int)), *w.date_range())
    corpus=w.corpus(scope)
    retriever=Retriever(corpus)
    cases=[]
    for q,pattern in CASES:
        found=retriever.search(q,k=5)
        hits=sum(bool(re.search(pattern,str(s),re.I)) for s in found.review_text)
        cases.append({"query":q,"retrieved":len(found),"keyword_hits":hits,"keyword_precision_at_5":round(hits/5,3),
                      "example_review_ids":found.review_id.tolist()})
    result={"scope":{"start":str(scope.start),"end":str(scope.end),"reviews":len(corpus)},
            "method":"Fixed query keyword overlap proxy, not human-rated retrieval quality or LLM accuracy.",
            "cases":cases,"macro_keyword_precision_at_5":round(sum(c["keyword_precision_at_5"] for c in cases)/len(cases),3),
            "out_of_vocabulary_query_abstains":retriever.search("zzqxunmatchabletoken").empty,
            "live_llm":"not run (requires API key and --live flag)"}
    if live:
        q="What do negative reviews say about login or verification? Suggest investigation steps."
        ev=serialize_evidence(retriever.search(q,negative_only=True))
        try:
            answer,meta=generate(q,w.evidence_context(scope),ev)
            result["live_llm"]={"status":answer.status,"citation_ids_validated":True,"model":meta["model"],
                                "usage":meta,"finding_count":len(answer.findings),
                                "caveat":"Live smoke test validates schema and evidence IDs, not semantic factuality."}
        except LLMFailure as e:
            result["live_llm"]={"status":"failed","error":str(e)}
    if output:
        p=Path(output);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db",type=Path,default=DB)
    parser.add_argument("--output",type=Path,default=None)
    parser.add_argument("--live",action="store_true",help="Opt in to one actual Groq request using your configured key")
    args=parser.parse_args()
    result=evaluate(args.db,args.output,args.live)
    if args.live and isinstance(result["live_llm"],dict) and result["live_llm"].get("status")=="failed":
        raise SystemExit(1)
if __name__=="__main__":
    main()

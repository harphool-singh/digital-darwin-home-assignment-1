"""Run the live system and score outputs and traces against independent case labels."""
import asyncio
import json
import re
from pathlib import Path
from app.run import run_batch
from app.tools import ROOT


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def score(expected, output):
    records={r["case_id"]:r for r in read_jsonl(output/"results.jsonl")}
    details=[]
    for target in expected:
        key=target["case_id"]
        row=records[key]
        events=read_jsonl(output/"traces"/(key+".jsonl"))
        agents={e["args"]["to"] for e in events if e["event"]=="delegate" and e["agent"]=="orchestrator"}
        tools={e["tool"] for e in events if e["event"]=="tool_result"}
        available={c for e in events if e["event"]=="tool_result" for c in e["args"]["result"].get("citations",[])}
        answer=row["final_answer"]
        fields=all(answer.get(k)==v for k,v in target["fields"].items())
        reply=answer["reply_draft"].replace(",","").casefold()
        reply_matches=all(re.search(pattern,reply,re.I) for pattern in target["reply_patterns"])
        cited=set(row["citations"])
        # Multiple relevant articles/tools can be legitimate. Each group needs at least one match.
        covers=lambda groups,actual: all(set(group)&actual for group in groups)
        operations_failed=any(e["event"]=="error" and e["agent"]=="orchestrator" for e in events)
        details.append({"case_id":key,"target_status":target["status"],"status":row["status"],
            "infrastructure_or_agent_error":operations_failed,
            "reply_matches":bool(reply_matches),
            "answer_correct":not operations_failed and row["status"]==target["status"] and fields and reply_matches,
            "agents_correct":agents==set(target["agents"]),
            "tools_correct":not operations_failed and covers(target["tools"],tools),
            "citations_correct":not operations_failed and cited<=available and covers(target["citations"],cited)})
    total=len(details)
    abstained=[d for d in details if d["target_status"]=="abstained"]
    return {"mode":"live","cases":total,"answer_accuracy":sum(d["answer_correct"] for d in details)/total,
        "correct_abstained_answers":sum(d["answer_correct"] for d in abstained),
        "expected_abstentions":len(abstained),
        "sub_agent_accuracy":sum(d["agents_correct"] for d in details)/total,
        "tool_choice_accuracy":sum(d["tools_correct"] for d in details)/total,
        "citation_accuracy":sum(d["citations_correct"] for d in details)/total,
        "failed_cases":sum(d["infrastructure_or_agent_error"] for d in details),"details":details}


async def main():
    output=ROOT/"eval"/"run"
    await run_batch(ROOT/"data"/"cases.jsonl",output)
    report=score(read_jsonl(ROOT/"data"/"expected.jsonl"),output)
    if report["failed_cases"]==report["cases"]:
        report["evaluation_status"]="blocked"
        events=read_jsonl(output/"traces"/"case-01.jsonl")
        report["first_error"]=next((e["args"].get("reason") for e in events if e["event"]=="error"),None)
        for key in ("answer_accuracy","sub_agent_accuracy","tool_choice_accuracy","citation_accuracy"):
            report[key]=None
    else:
        report["evaluation_status"]="completed" if report["failed_cases"]==0 else "partial"
    path=ROOT/"eval"/"results.json"
    path.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print({k:v for k,v in report.items() if k!="details"})
    if report["failed_cases"]==report["cases"]:
        raise SystemExit("All cases failed. Inspect the error events before interpreting the report.")


if __name__=="__main__":
    asyncio.run(main())

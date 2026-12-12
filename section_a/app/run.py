"""Batch runner for newline-delimited support cases."""
import argparse
import asyncio
import hashlib
import json
import re
import tempfile
from contextlib import AsyncExitStack
from pathlib import Path
from app.agents import Case, empty_result
from app.runtime import Chat, connect


def json_line(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)+"\n"


def safe_name(identifier):
    if re.fullmatch(r"[A-Za-z0-9_-]{1,100}", identifier) and not re.fullmatch(
            r"(?i:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])",identifier):
        return identifier
    return "case-"+hashlib.sha256(identifier.encode()).hexdigest()


async def run_batch(source, output, connector=connect, model=None):
    traces=output/"traces"
    traces.mkdir(parents=True,exist_ok=True)
    model=model or Chat()
    seen=set()
    async with AsyncExitStack() as stack:
        pool=None
        failure=None
        try:
            pool=await stack.enter_async_context(connector())
        except Exception as exc:
            failure="MCP startup failed: "+str(exc)
        with tempfile.TemporaryDirectory(dir=output) as work:
            stage=Path(work)
            with source.open(encoding="utf-8-sig") as stream, (stage/"results.jsonl").open("w",encoding="utf-8") as dest:
                for index,line in enumerate(stream,1):
                    if not line.strip():
                        continue
                    identifier=f"invalid-line-{index}"
                    try:
                        row=json.loads(line)
                        candidate=row["case_id"]
                        if not isinstance(candidate,str) or not candidate:
                            raise ValueError("Invalid case ID")
                        identifier=candidate
                        if safe_name(identifier).casefold() in seen:
                            identifier=f"duplicate-line-{index}"
                            raise ValueError("Duplicate case ID")
                        case=Case(identifier,row["input"],pool,model)
                        if failure:
                            raise ValueError(failure)
                        result=await case.run()
                    except Exception as exc:
                        case=Case(identifier,{},pool,model)
                        result=empty_result(identifier," ".join(str(exc).split()[:85]))
                        case.log("orchestrator","error",args={"reason":str(exc)},status="error")
                        case.log("orchestrator","final",args={"result":result,"llm_calls":0},status="abstained")
                    name=safe_name(identifier)
                    seen.add(name.casefold())
                    temporary=stage/"trace.tmp"
                    temporary.write_text("".join(map(json_line,case.trace)),encoding="utf-8")
                    temporary.replace(traces/(name+".jsonl"))
                    dest.write(json_line(result))
            (stage/"results.jsonl").replace(output/"results.jsonl")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    asyncio.run(run_batch(args.input,args.output))

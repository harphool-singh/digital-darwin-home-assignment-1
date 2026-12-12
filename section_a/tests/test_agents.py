import asyncio
import importlib.util
import json
import os
import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import patch

from app.agents import Case, ROLES
from app.evaluate import read_jsonl
from app.run import run_batch
from app.runtime import connect
from app import tools

NOW="2026-12-01T10:00:00+05:30"


class DirectPool:
    """Test double for stdio only. Executes the actual SQLite, KB and policy functions."""
    def __init__(self,failures=0):
        import inspect
        self.handlers={f.__name__:f for group in tools.SERVERS.values() for f in group}
        self.schemas={name:{"parameters":{"properties":dict.fromkeys(inspect.signature(f).parameters,{})}}
                      for name,f in self.handlers.items()}
        self.failures=failures
        self.attempts=0

    async def call(self,name,args):
        self.attempts+=1
        if self.attempts<=self.failures:
            raise OSError("temporary tool failure")
        return self.handlers[name](**args)


class ScriptedChat:
    """Recorded decision shapes for one damaged-item case, independent of benchmark labels."""
    async def ask(self,instruction,ctx):
        agent=ctx.get("agent")
        if agent=="triage_agent":
            previous=ctx["tool_results"]
            if not previous:
                return {"calls":[{"tool":"kb_search","args":{"query":"damaged grocery item"}}],"done":False}
            article=previous[-1]["result"]["matches"][0]["id"]
            return {"calls":[{"tool":"kb_get_article","args":{"article_id":article}}],"note":"damaged packet"}
        if agent=="account_agent":
            return {"calls":[{"tool":"order_get","args":{"order_id":"O001"}}]}
        if agent=="policy_agent":
            calls=[{"tool":name,"args":{"order_id":"O001","quantities":{"MILK":1}}}
                   for name in ctx["tools"]]
            return {"calls":calls}
        if not ctx["notes"]:
            return {"plan":[{"to":name,"goal":"Check the damaged milk request"} for name in ROLES]}
        e=ctx["tool_results"]
        article=next(x["result"]["citations"][0] for x in e if x["tool"]=="kb_get_article")
        price=next(x["result"]["refund_amount_inr"] for x in e if x["tool"]=="compute_refund_amount")
        return {"status":"answered","final_answer":{"category":"damaged_item","priority":"P2",
            "refund_amount_inr":price,"refund_eligible":True,"kb_article_ids":[article],
            "reply_draft":f"Your damaged milk packet is eligible for an INR {price:g} refund."},
            "citations":["orders:O001",article]}


class WorkflowTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        env=patch.dict(os.environ,DATA_DB=str(tools.ROOT/"data"/"support.sqlite"),
                       DOCS_DIR=str(tools.ROOT/"data"/"docs"))
        env.start()
        self.addCleanup(env.stop)

    def case(self,failures=0):
        return Case("test",{"text":"O001: one milk packet arrived damaged.","as_of":NOW},
                    DirectPool(failures),ScriptedChat())

    async def test_retry_then_answer(self):
        case=self.case(1)
        result=await case.run()
        self.assertEqual((result["status"],result["final_answer"]["refund_amount_inr"]),("answered",54))
        self.assertLessEqual(case.calls,10)
        self.assertEqual(sum(r["event"]=="error" for r in case.trace),1)
        delegation=[r["args"] for r in case.trace if r["event"]=="delegate"]
        self.assertEqual(len(delegation),6)
        for msg in delegation:
            self.assertEqual(set(msg),{"from","to","goal","inputs"})
        for row in case.trace:
            self.assertEqual(set(row),{"step","agent","event","tool","args","status","latency_ms"})

    async def test_double_failure_abstains(self):
        case=self.case(2)
        result=await case.run()
        self.assertEqual(case.pool.attempts,2)
        self.assertEqual(result["status"],"abstained")
        self.assertIn("failed twice",result["final_answer"]["reply_draft"])

    async def test_reject_unsupported_amount_citation_and_record(self):
        case=self.case()
        result=await case.run()
        result["final_answer"]["refund_amount_inr"]=12345
        with self.assertRaises(ValueError):
            case.validate(result)
        result["citations"].append("KB-999")
        with self.assertRaises(ValueError):
            case.validate(result)
        with self.assertRaises(ValueError):
            case.verify_reference("order_id","O099")

    async def test_call_budget(self):
        case=self.case()
        case.calls=10
        with self.assertRaises(ValueError):
            await case.ask("anything")

    async def test_batch_survives_corrupt_input(self):
        @asynccontextmanager
        async def direct():
            yield DirectPool()
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)
            source=path/"cases.jsonl"
            source.write_text('bad json\n'+json.dumps({"case_id":"good","input":self.case().request}))
            await run_batch(source,path/"out",direct,ScriptedChat())
            rows=read_jsonl(path/"out"/"results.jsonl")
            self.assertEqual([r["status"] for r in rows],["abstained","answered"])
            self.assertEqual(len(list((path/"out"/"traces").glob("*.jsonl"))),2)

    @unittest.skipUnless(importlib.util.find_spec("mcp"),"Install requirements.txt for stdio test")
    async def test_live_stdio_without_llm(self):
        async with connect() as pool:
            self.assertEqual(len(pool.schemas),9)
            for name,args in [
                ("order_get",{"order_id":"O001"}),
                ("kb_get_article",{"article_id":"KB-002"}),
                ("compute_refund_amount",{"order_id":"O001","as_of":NOW,"quantities":{"MILK":1}})]:
                self.assertTrue((await pool.call(name,args))["citations"])

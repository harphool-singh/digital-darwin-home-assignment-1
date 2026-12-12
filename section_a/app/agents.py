"""Model-directed delegation, evidence collection and grounded case synthesis."""
import json
import re
import time
from datetime import datetime
from app.tools import IST, SERVERS, instant

ROLES = {
    "triage_agent": ("helpdesk_kb", "Determine category and priority. Search and read the relevant article."),
    "account_agent": ("crm_db", "Resolve referenced customers and orders. Gather only relevant records and refund history."),
    "policy_agent": ("refund_policy", "Identify the exact affected SKU and quantity from account evidence. "
                     "For a priced claim check eligibility, amount and escalation, batching independent checks. "
                     "Skip pricing when the claim is unclear or informational."),
}
CATEGORIES = ("late_delivery","damaged_item","missing_item","wrong_item","refund_status","other")
STATUSES = ("answered","needs_clarification","abstained")


def empty_result(case_id, reason):
    return {"case_id":case_id,"status":"abstained","final_answer":{
        "category":"other","priority":"P3","refund_eligible":False,"refund_amount_inr":None,
        "kb_article_ids":[],"reply_draft":reason},"citations":[]}


class Case:
    def __init__(self, case_id, request, pool, model):
        self.id = case_id
        self.request = dict(request)
        self.pool = pool
        self.model = model
        self.trace = []
        self.evidence = []
        self.notes = {}
        self.calls = 0

    def log(self, agent, event, tool=None, args=None, status="ok", latency=0):
        self.trace.append({"step":len(self.trace)+1,"agent":agent,"event":event,"tool":tool,
                           "args":args or {},"status":status,"latency_ms":round(latency,2)})

    async def ask(self, instruction, **extra):
        if self.calls >= 10:
            raise ValueError("Case exceeded its model call budget")
        self.calls += 1
        return await self.model.ask(instruction, {"input":self.request,"notes":self.notes,
                                    "tool_results":self.evidence, **extra})

    def verify_reference(self, key, value):
        if not value:
            raise ValueError("Empty record identifier")
        text = self.request["text"]
        if re.search(r"(?<!\w)"+re.escape(value)+r"(?!\w)", text,re.I):
            return
        if any(key==name and value==field for e in self.evidence
               for record in [e["result"].get("order") or {}, e["result"].get("customer") or {},
                              *e["result"].get("orders",[])] for name,field in record.items()):
            return
        raise ValueError("Record identifier lacks evidence")

    async def use(self, agent, name, args, allowed):
        if name not in allowed or not isinstance(args,dict):
            raise ValueError("Invalid tool selection")
        if "as_of" in self.pool.schemas[name]["parameters"].get("properties",{}):
            args = {**args,"as_of":self.request["as_of"]}
        for key in ("order_id","customer_id"):
            if args.get(key):
                self.verify_reference(key,args[key])
        for attempt in (1,2):
            started=time.perf_counter()
            self.log(agent,"tool_call",name,args)
            try:
                result = await self.pool.call(name,args)
            except Exception as exc:
                self.log(agent,"error",name,{"attempt":attempt,"reason":str(exc)}, "error",
                         (time.perf_counter()-started)*1000)
                if attempt==2:
                    raise ValueError(f"{name} failed twice. Its evidence is unavailable.") from exc
            else:
                self.evidence.append({"tool":name,"args":args,"result":result})
                self.log(agent,"tool_result",name,{"result":result},latency=(time.perf_counter()-started)*1000)
                return result

    async def specialist(self, agent, goal, remaining):
        server, role = ROLES[agent]
        allowed = {fn.__name__:self.pool.schemas[fn.__name__] for fn in SERVERS[server]}
        handoff={"from":"orchestrator","to":agent,"goal":goal,"inputs":self.request}
        self.log("orchestrator","delegate",args=handoff)
        while True:
            decision = await self.ask(role+" Choose your own tools from the schemas. Return "
                '{"calls":[{"tool":"name","args":{}}],"note":"finding or next action","done":true}. '
                "Batch independent calls. Set done=false after KB search if you still need to read the article, "
                "or after an order lookup if you still need customer or refund history. "
                "Use [] for calls when the case needs no lookup from you. Omit guesses. "
                "Only use order/customer IDs in the request or retrieved records. "
                "When reading a KB article, use an ID returned by search.", agent=agent,handoff=handoff,tools=allowed)
            if not isinstance(decision["calls"],list) or len(decision["calls"])>10:
                raise ValueError("Invalid tool batch.")
            for call in decision["calls"]:
                await self.use(agent,call["tool"],call["args"],allowed)
            self.notes[agent] = str(decision.get("note",""))
            if decision.get("done",True) or self.calls >= 9-remaining:
                break
        self.log(agent,"delegate",args={"from":agent,"to":"orchestrator","goal":goal,
                 "inputs":{"note":self.notes[agent],"evidence_steps":len(self.evidence)}})

    async def run(self):
        try:
            if not isinstance(self.request.get("text"),str) or not self.request["text"].strip():
                raise ValueError("No customer message was supplied.")
            supplied=self.request.get("as_of")
            self.request["as_of"]=(instant(supplied) if supplied else datetime.now(IST)).isoformat()
            plan=await self.ask('Plan the handling of this support case. Return {"plan":[{"to":"triage_agent",'
                '"goal":"..."}, ...]}. Include triage_agent, account_agent and policy_agent once each. '
                "Place account before policy for claims that need order facts. Give each a case-specific goal.")
            steps=plan["plan"]
            if len(steps)!=3 or {s["to"] for s in steps}!=set(ROLES):
                raise ValueError("Incomplete delegation plan.")
            self.log("orchestrator","plan",args=plan)
            for i,step in enumerate(steps):
                await self.specialist(step["to"],step["goal"],2-i)
            answer=await self.ask('Synthesize the evidence. Return {"status":"answered|abstained|needs_clarification",'
                '"final_answer":{"category":"late_delivery|damaged_item|missing_item|wrong_item|refund_status|other",'
                '"priority":"P1|P2|P3","refund_eligible":false,"refund_amount_inr":null,"kb_article_ids":[],'
                '"reply_draft":"at most 100 words"},"citations":[]}. Cite only identifiers seen in actual tool results. '
                "Ask one specific question if details are ambiguous. Abstain with a reason for unknown facts. "
                "P1 means escalation; P2 means refund or replacement due; P3 means information only. "
                "Use P3 for unclear cases awaiting details. For a general policy question, use category other. "
                "A customers tier_valid_until is inclusive on the IST date. Only assert wallet entitlement from evidence. "
                "Report prior refund status without issuing another refund. For a claim use the computed eligible amount "
                "and escalation decision. Escalation overrides instant wallet approval. Never say you issued a refund.")
            result=self.validate(answer)
        except Exception as exc:
            self.log("orchestrator","error",args={"reason":str(exc)},status="error")
            reason=str(exc) if isinstance(exc,ValueError) else "Required service or case data unavailable."
            result=empty_result(self.id,"Unable to verify this case. "+" ".join(reason.split()[:65]))
        self.log("orchestrator","final",args={"result":result,"llm_calls":self.calls},status=result["status"])
        return result

    def validate(self, answer):
        status=answer["status"]
        facts=answer["final_answer"]
        cited=answer["citations"]
        permitted={c for e in self.evidence for c in e["result"].get("citations",[])}
        if status not in STATUSES or facts["category"] not in CATEGORIES or facts["priority"] not in ("P1","P2","P3"):
            raise ValueError("Invalid case classification.")
        if not isinstance(cited,list) or not set(cited)<=permitted:
            raise ValueError("Unverified evidence citation.")
        if not isinstance(facts["kb_article_ids"],list) or any(
                not k.startswith("KB-") or k not in cited for k in facts["kb_article_ids"]):
            raise ValueError("Unverified help article.")
        if not isinstance(facts["reply_draft"],str) or not 1<=len(facts["reply_draft"].split())<=100:
            raise ValueError("Invalid reply length.")
        if status=="answered" and not cited:
            raise ValueError("No supporting evidence found.")
        if type(facts["refund_eligible"]) is not bool:
            raise ValueError("Invalid refund decision.")
        if set(facts)!={"category","priority","refund_eligible","refund_amount_inr","kb_article_ids","reply_draft"}:
            raise ValueError("Unexpected answer fields.")
        if status=="answered" and any(e["tool"]=="escalation_check" and e["result"].get("escalate")
                                      for e in self.evidence) and facts["priority"]!="P1":
            raise ValueError("A verified escalation must be handled at P1.")
        if facts["refund_eligible"]:
            if status!="answered" or type(facts["refund_amount_inr"]) not in (int,float):
                raise ValueError("Incomplete priced claim.")
            decisions={e["tool"]:e for e in self.evidence if e["tool"] in {
                "check_refund_eligibility","compute_refund_amount","escalation_check"}}
            if len(decisions)!=3:
                raise ValueError("Missing refund policy checks.")
            policy=decisions["escalation_check"]["result"]
            if not policy.get("refund_eligible") or any(
                    e["result"].get("order_id")!=policy["order_id"] or
                    e["result"].get("eligible_quantities")!=policy["eligible_quantities"] or
                    e["result"].get("refund_amount_inr")!=facts["refund_amount_inr"] for e in decisions.values()):
                raise ValueError("Refund does not match the verified claim.")
            if "orders:"+policy["order_id"] not in cited or facts["priority"]!=("P1" if policy["escalate"] else "P2"):
                raise ValueError("Missing order citation or incorrect escalation priority.")
        elif facts["refund_amount_inr"] is not None:
            raise ValueError("Unexpected amount without a refund.")
        return {"case_id":self.id,"status":status,"final_answer":facts,"citations":cited}

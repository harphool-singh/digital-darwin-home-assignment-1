"""Verify benchmark labels against the shipped data without asking an LLM."""
import unittest
from unittest.mock import patch
import os

from app.evaluate import read_jsonl
from app.tools import ROOT, escalation_check, refunds_list


class BenchmarkTests(unittest.TestCase):
    def test_labels_and_fixtures(self):
        cases=read_jsonl(ROOT/"data"/"cases.jsonl")
        targets=read_jsonl(ROOT/"data"/"expected.jsonl")
        self.assertEqual(len(cases),20)
        self.assertEqual(len({r["case_id"] for r in cases}),20)
        self.assertEqual([r["case_id"] for r in cases],[r["case_id"] for r in targets])
        self.assertEqual({r["status"] for r in targets},{"answered","needs_clarification","abstained"})
        for target in targets:
            for group in target["citations"]:
                for item in group:
                    if item.startswith("KB-"):
                        self.assertTrue((ROOT/"data"/"docs"/(item+".md")).is_file())
        claims={
            1:("O001",{"MILK":1}),2:("O002",None),3:("O003",{"RICE":1}),
            4:("O004",{"MILK":1}),5:("O005",None),6:("O006",None),7:("O007",{"MILK":1}),
            10:("O010",{"MILK":1}),11:("O011",{"MILK":1}),12:("O012",{"RICE":1}),
            13:("O013",{"RICE":1}),14:("O014",None)}
        with patch.dict(os.environ,DATA_DB=str(ROOT/"data"/"support.sqlite")):
            for index,(oid,quantities) in claims.items():
                with self.subTest(case=index):
                    moment=cases[index-1]["input"]["as_of"]
                    expected=targets[index-1]["fields"]
                    decision=escalation_check(oid,moment,quantities)
                    self.assertEqual(decision["refund_amount_inr"],expected["refund_amount_inr"])
                    self.assertEqual(decision["refund_eligible"],expected["refund_eligible"])
                    self.assertEqual(decision["escalate"],expected["priority"]=="P1")
            recorded=refunds_list("C009",cases[8]["input"]["as_of"],"O009")["refunds"]
            self.assertEqual([r["amount_inr"] for r in recorded],[54])

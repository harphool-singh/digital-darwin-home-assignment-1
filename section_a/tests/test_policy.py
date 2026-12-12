import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import tools
from generate_db import build

NOW="2026-12-01T10:00:00+05:30"


class PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder=tempfile.TemporaryDirectory()
        cls.db=Path(cls.folder.name)/"test.sqlite"
        build(cls.db)
        cls.env=patch.dict(os.environ,DATA_DB=str(cls.db),DOCS_DIR=str(tools.ROOT/"data"/"docs"))
        cls.env.start()

    @classmethod
    def tearDownClass(cls):
        cls.env.stop()
        cls.folder.cleanup()

    def test_windows_and_fees(self):
        tests=[
            ("2026-12-02T04:30:00Z",{"MILK":1},54),
            ("2026-12-02T04:30:01Z",{"MILK":1},None),
            ("2026-12-07T10:00:00+05:30",{"RICE":1},162),
            ("2026-12-07T10:00:01+05:30",{"RICE":1},None),
            (NOW,{"MILK":2},108),(NOW,None,290),
            ("2026-12-04T10:00:00+05:30",None,162),
            ("2026-11-29T10:00:00+05:30",None,None)]
        for clock,claim,amount in tests:
            with self.subTest(clock=clock,claim=claim):
                self.assertEqual(tools.quote("O001",clock,claim)["refund_amount_inr"],amount)
        self.assertFalse(tools.quote("O008",NOW,None)["refund_eligible"])

    def test_invalid_claims(self):
        for claim in ({}, {"FAKE":1},{"MILK":0},{"MILK":-1},{"MILK":3},{"MILK":True}):
            with self.assertRaises(ValueError):
                tools.quote("O001",NOW,claim)
        self.assertFalse(tools.quote("NO-SUCH-ORDER",NOW,None)["available"])

    def test_threshold_and_customer_scope(self):
        self.assertFalse(tools.escalation_check("O005",NOW)["escalate"])
        self.assertTrue(tools.escalation_check("O006",NOW)["escalate"])
        current=tools.escalation_check("O007",NOW,{"MILK":1})
        self.assertEqual(current["prior_refunds"],3)
        self.assertTrue(current["escalate"])
        self.assertEqual(tools.escalation_check("O001",NOW)["prior_refunds"],0)
        self.assertEqual(tools.escalation_check("O007","2026-12-03T09:00:00+05:30")["prior_refunds"],3)
        self.assertEqual(tools.escalation_check("O007","2026-12-03T09:00:01+05:30")["prior_refunds"],2)
        self.assertEqual(tools.escalation_check("O007","2026-11-28T09:00:00+05:30")["prior_refunds"],2)

    def test_wallet(self):
        self.assertTrue(tools.check_refund_eligibility("O001",NOW)["instant_wallet"])
        self.assertFalse(tools.check_refund_eligibility("O004",NOW)["instant_wallet"])
        self.assertFalse(tools.check_refund_eligibility("O002",NOW)["instant_wallet"])

    def test_round_only_once(self):
        import sqlite3
        from contextlib import closing
        with closing(sqlite3.connect(self.db)) as db:
            db.execute("INSERT INTO orders VALUES ('PENNY','C001',?,'delivered',1,0)",(NOW,))
            db.executemany("INSERT INTO order_items VALUES ('PENNY',?,?,0,1,10)",[(s,s) for s in "ABC"])
            db.commit()
        self.assertEqual(tools.quote("PENNY",NOW,{"A":1,"B":1})["refund_amount_inr"],19.33)

    def test_read_only_crm_and_kb(self):
        self.assertEqual(len(tools.orders_list("C007")["orders"]),2)
        self.assertEqual(tools.refunds_list("C009",NOW,"O009")["citations"],["refunds:R004"])
        self.assertEqual(tools.refunds_list("C009","2026-12-01T08:00:00+05:30","O009")["refunds"],[])
        self.assertIsNone(tools.order_get("' OR 1=1 --")["order"])
        self.assertEqual(tools.kb_search("nonperishable refund deadline",1)["matches"][0]["id"],"KB-007")
        self.assertEqual(tools.kb_search("zzzzzz")["matches"],[])
        self.assertIn("Gold",tools.kb_get_article("KB-010")["text"])
        self.assertIsNone(tools.kb_get_article("../README")["text"])

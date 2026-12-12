"""Read-only CRM, document retrieval and deterministic refund policy tools."""
import math
import os
import re
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IST = timezone(timedelta(hours=5, minutes=30))
CENT = Decimal("0.01")


def instant(value):
    timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=IST)
    return timestamp.astimezone(IST)


def rows(sql, *params):
    path = Path(os.environ.get("DATA_DB", ROOT / "data" / "support.sqlite")).resolve()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        return [dict(r) for r in db.execute(sql, params)]


def customer_get(customer_id: str) -> dict:
    """Look up a customer and membership by exact customer ID."""
    found = rows("SELECT * FROM customers WHERE customer_id=?", customer_id)
    return {"customer": next(iter(found), None), "citations": ["customers:"+customer_id] if found else []}


def orders_list(customer_id: str) -> dict:
    """List the orders belonging to a customer to resolve an order reference."""
    found = rows("SELECT * FROM orders WHERE customer_id=? ORDER BY delivered_at DESC", customer_id)
    return {"orders": found, "citations": ["orders:"+r["order_id"] for r in found]}


def order_get(order_id: str) -> dict:
    """Read an order, its delivery status, line quantities, SKU prices, coupon and delivery fee."""
    found = rows("SELECT * FROM orders WHERE order_id=?", order_id)
    items = rows("SELECT * FROM order_items WHERE order_id=? ORDER BY sku", order_id)
    return {"order": next(iter(found), None), "items": items, "citations": ["orders:"+order_id] if found else []}


def refunds_list(customer_id: str, as_of: str, order_id: str = "") -> dict:
    """Read historical refunds through the case time, optionally for just one order."""
    records = rows("SELECT r.* FROM refunds r JOIN orders o ON o.order_id=r.order_id "
                   "WHERE o.customer_id=? AND (?='' OR r.order_id=?) ORDER BY r.created_at",
                   customer_id, order_id, order_id)
    found = [r for r in records if instant(r["created_at"]) <= instant(as_of)]
    return {"refunds": found, "citations": ["refunds:"+r["refund_id"] for r in found]}


def articles():
    directory = Path(os.environ.get("DOCS_DIR", ROOT / "data" / "docs"))
    if not directory.is_dir():
        raise FileNotFoundError("Help article folder unavailable")
    return sorted(directory.glob("KB-*.md"))


def terms(text):
    words = re.findall(r"[^\W_]+", text.casefold())
    stop = set("a an and for is it on what how my the to of in hai ka ki ko kya".split())
    return Counter(w for w in words if w not in stop)


def kb_search(query: str, limit: int = 4) -> dict:
    """Rank matching English or Hinglish articles. Read a selected article for evidence."""
    docs = []
    for path in articles():
        body = path.read_text(encoding="utf-8-sig")
        title = body.splitlines()[0].lstrip("# ") if body else ""
        docs.append((path.stem, title, terms(title+" "+title+" "+body)))
    q = terms(query)
    scores = []
    for key, title, counts in docs:
        score = sum(math.log1p(len(docs)/(1+sum(w in d[2] for d in docs))) *
                    counts[w]/(counts[w]+1.2) for w in q if w in counts)
        if score:
            scores.append((score, key, title))
    ranked = sorted(scores, key=lambda row: (-row[0], row[1]))[:max(1,min(limit,10))]
    return {"matches": [{"id": k, "title": t} for _, k, t in ranked], "citations": []}


def kb_get_article(article_id: str) -> dict:
    """Read a specific help article by its KB identifier."""
    for path in articles():
        if path.stem == article_id:
            return {"text": path.read_text(encoding="utf-8-sig"), "citations": [article_id]}
    return {"text": None, "citations": []}


def quote(order_id, as_of, quantities):
    record = order_get(order_id)
    order = record["order"]
    if not order:
        return {"available": False, "citations": [], "reason": "Unknown order"}
    claim_time = instant(as_of)
    amounts = {}
    counts = {}
    for item in record["items"]:
        sku = item["sku"]
        unit = Decimal(str(item["unit_price_inr"]))
        if sku in amounts or item["qty"] <= 0 or unit < 0:
            raise ValueError("Inconsistent order line data")
        counts[sku] = item["qty"]
        amounts[sku] = unit * counts[sku]
    requested = counts if quantities is None else quantities
    if not requested or any(k not in counts or type(v) is not int or not 1 <= v <= counts[k]
                            for k, v in requested.items()):
        raise ValueError("Claim must identify purchased SKUs and valid quantities")
    gross = sum(amounts.values())
    coupon = Decimal(str(order["coupon_inr"] or 0))
    if not 0 <= coupon <= gross:
        raise ValueError("Coupon outside merchandise value")
    delivered = order["delivered_at"]
    age = claim_time - instant(delivered) if delivered else None
    eligible = {}
    for item in record["items"]:
        sku = item["sku"]
        if sku in requested:
            window = timedelta(hours=48 if item["perishable"] else 168)
            if age is not None and timedelta(0) <= age <= window:
                eligible[sku] = requested[sku]
    share = sum(amounts[k] * v / counts[k] for k,v in eligible.items())
    net = share * (gross-coupon)/gross if gross else Decimal(0)
    if eligible == counts:
        net += Decimal(str(order["delivery_fee_inr"] or 0))
    return {"available": True, "order_id": order_id, "eligible_quantities": eligible,
            "refund_eligible": bool(eligible), "refund_amount_inr": float(net.quantize(CENT, rounding=ROUND_HALF_UP)) if eligible else None,
            "citations": record["citations"]}


def compute_refund_amount(order_id: str, as_of: str, quantities: dict[str,int] | None = None) -> dict:
    """Price eligible quantities after coupon allocation. Omit quantities ONLY for an explicit full-order claim."""
    return quote(order_id, as_of, quantities)


def check_refund_eligibility(order_id: str, as_of: str, quantities: dict[str,int] | None = None) -> dict:
    """Check item windows and active Gold wallet entitlement at as_of. Omit quantities for full order."""
    result = quote(order_id, as_of, quantities)
    if result["available"]:
        customer = customer_get(order_get(order_id)["order"]["customer_id"])
        member = customer["customer"]
        active = bool(member and member["tier"] == "gold" and member["tier_valid_until"] and
                      date.fromisoformat(member["tier_valid_until"][:10]) >= instant(as_of).date())
        result.update(instant_wallet=bool(result["refund_eligible"] and active))
        result["citations"] += customer["citations"]
    return result


def escalation_check(order_id: str, as_of: str, quantities: dict[str,int] | None = None) -> dict:
    """Check the claim value and the customer's prior refunds across orders in the last 30 days."""
    result = quote(order_id, as_of, quantities)
    if not result["available"]:
        return result
    customer = order_get(order_id)["order"]["customer_id"]
    prior = refunds_list(customer, as_of)["refunds"]
    end = instant(as_of)
    recent = [r for r in prior if end-timedelta(days=30) <= instant(r["created_at"]) < end]
    high = (result["refund_amount_inr"] or 0) > 5000
    result.update(escalate=high or len(recent)>=3, prior_refunds=len(recent), above_limit=high)
    result["citations"] += ["refunds:"+r["refund_id"] for r in recent]
    return result


SERVERS = {
    "helpdesk_kb": (kb_search, kb_get_article),
    "crm_db": (customer_get, orders_list, order_get, refunds_list),
    "refund_policy": (check_refund_eligibility, compute_refund_amount, escalation_check),
}

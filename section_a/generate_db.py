"""Create the reproducible fictional SQLite fixture. Supply a new output path."""
import argparse
import sqlite3
from contextlib import closing
from pathlib import Path

DEFAULT = Path(__file__).parent/"data"/"support.sqlite"


def build(path):
    if path.exists():
        raise FileExistsError(f"Choose a new filename: {path}")
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
        PRAGMA foreign_keys=ON;
        CREATE TABLE customers(customer_id TEXT PRIMARY KEY,name TEXT,tier TEXT,tier_valid_until TEXT);
        CREATE TABLE orders(order_id TEXT PRIMARY KEY, customer_id TEXT REFERENCES customers,
          delivered_at TEXT,status TEXT,coupon_inr NUMERIC,delivery_fee_inr NUMERIC);
        CREATE TABLE order_items(order_id TEXT REFERENCES orders,sku TEXT,name TEXT,perishable INTEGER,
          qty INTEGER,unit_price_inr NUMERIC,PRIMARY KEY(order_id,sku));
        CREATE TABLE refunds(refund_id TEXT PRIMARY KEY,order_id TEXT REFERENCES orders,amount_inr NUMERIC,created_at TEXT);
        CREATE INDEX orders_customer ON orders(customer_id);
        CREATE INDEX refunds_order ON refunds(order_id);
        """)
        for i in range(1,121):
            cid=f"C{i:03}"
            tier=("standard","gold","silver")[i%3]
            db.execute("INSERT INTO customers VALUES(?,?,?,?)",(cid,f"Demo Member {i:03}",tier,
                       "2026-12-01" if i==1 else "2026-11-29" if i==4 else "2027-01-31"))
        for i in range(1,241):
            oid=f"O{i:03}"
            cid=f"C{(i-1)%120+1:03}"
            delivered=None if i==8 else ("2026-10-10" if i>120 else "2026-11-30")+"T10:00:00+05:30"
            items=[("MILK","Milk",1,2,60),("RICE","Rice",0,1,180)]
            coupon,fee=30,20
            if i in (5,6):
                items=[("BULK","Bulk hamper",0,1,5000 if i==5 else 5001)]
                coupon=fee=0
            db.execute("INSERT INTO orders VALUES(?,?,?,?,?,?)",(oid,cid,delivered,
                       "in_transit" if i==8 else "delivered",coupon,fee))
            db.executemany("INSERT INTO order_items VALUES(?,?,?,?,?,?)",[(oid,*item) for item in items])
        for j,(oid,amount,created) in enumerate([
            ("O127",40,"2026-11-03"),("O127",50,"2026-11-14"),("O127",60,"2026-11-28"),
            ("O009",54,"2026-12-01"),("O129",20,"2026-10-15")],1):
            db.execute("INSERT INTO refunds VALUES(?,?,?,?)",(f"R{j:03}",oid,amount,created+"T09:00:00+05:30"))
        db.commit()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=DEFAULT)
    build(parser.parse_args().output)

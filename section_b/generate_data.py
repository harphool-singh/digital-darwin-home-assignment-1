"""Create the Section B complaint extraction data with Python 3.11 and the standard library."""

import argparse
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INTENTS = (
    "late_delivery", "missing_item", "damaged_item", "wrong_item",
    "refund_status", "payment_issue", "cancel_order", "other",
)
SIZES = {"train": 1600, "validation": 200, "test": 200}
FIELDS = ("intent", "sentiment", "order_id", "product_name", "city", "amount_inr")
PRODUCTS = [
    "basmati rice", "dog food", "pasta", "toor dal", "filter coffee", "shampoo",
    "whole wheat flour", "cashew nuts", "green tea", "paneer", "detergent powder",
    "milk", "garam masala", "face wash", "rolled oats", "turmeric powder",
    "brown bread", "ghee", "chocolate", "rock salt", "butter", "poha", "cumin seeds",
    "laundry soap", "almond milk", "red chilli powder", "peanut butter", "besan",
    "baby wipes", "popcorn", "noodles", "sunflower oil", "rajma", "curd",
    "coconut oil", "dishwash gel", "tea", "atta", "coffee", "jeera", "sugar",
]
CITIES = [
    "Mumbai", "Jaipur", "Chennai", "Patna", "Bengaluru", "Sikar", "Raipur", "Pune",
    "Ahmedabad", "Kochi", "Gurugram", "Delhi", "Lucknow", "Nagpur", "Bhopal",
    "Kolkata", "Surat", "Noida", "Kota", "Faridabad", "Chandigarh", "Thane",
    "New Delhi", "Navi Mumbai", "Ranchi", "Indore", "Hyderabad", "Mysuru",
]
# Reserve some entity values for evaluation to test copying unfamiliar names.
EXTRA = {
    "train": ([], []),
    "validation": (["ragi flour", "masala oats", "jaggery powder"], ["Udaipur", "Coimbatore"]),
    "test": (["kashmiri chilli powder", "soy chunks", "oat milk"], ["Visakhapatnam", "Greater Noida"]),
}

# A positive label expresses appreciation for support, even with a problem in the order.
TONE = {
    "train": {
        "negative": {
            "en": [
                "I'm really disappointed with the service this time.",
                "This is getting ridiculous. I have better things to do than chase support.",
                "Honestly I'm fed up with the way this has been handled.",
                "I'm upset that I have to keep following up on this.",
                "It's frustrating to get the same automated reply every time I ask.",
                "I've wasted my whole break on this and I'm pretty annoyed.",
                "This experience has been a real letdown.",
                "I'm tired of explaining this to a different person each time.",
            ],
            "hi": [
                "Baar baar batana pad raha hai, ab sach mein gussa aa raha hai.",
                "Aisi service se main bahut disappointed hoon.",
                "Itna time waste ho gaya hai, ye bilkul theek nahi hai.",
                "Har baar wahi reply milta hai. Bahut irritating hai yaar.",
                "Aapke support se iss baar bilkul khush nahi hoon.",
            ],
        },
        "positive": {
            "en": [
                "I'm really happy with how quickly your team got back to me.",
                "Your chat agent was very helpful, thanks for making this easy.",
                "I appreciate the clear instructions your team sent earlier.",
                "The person on the phone was lovely and I'm pleased with the support.",
                "Thanks for the quick response, your team has been great so far.",
            ],
            "hi": [
                "Aapki team ne kaafi help ki, dil se thank you.",
                "Pichli chat mein bahut achhi help mili, thanks!",
                "Itni jaldi reply mila, mujhe aapki service bahut pasand aayi.",
            ],
        },
    },
    "validation": {
        "negative": {
            "en": [
                "I'm losing patience after three rounds of this chat.",
                "I've had a terrible experience using the app today.",
                "It's so annoying having to do all of this again.",
            ],
            "hi": [
                "Ab toh hadd ho gayi hai, is service se main tang aa gaya hoon.",
                "Itne chakkar lagwa diye, bahut bura experience raha.",
            ],
        },
        "positive": {
            "en": [
                "I'm impressed by how patiently the agent listened to me.",
                "I loved how easy it was to reach your team today.",
            ],
            "hi": [
                "Itne dhyaan se meri baat suni, kaafi achha laga.",
            ],
        },
    },
    "test": {
        "negative": {
            "en": [
                "What a waste of my evening. I'm seriously unhappy with this service.",
                "I expected better from you and this has really put me off.",
                "Dealing with the help centre today has been a nightmare.",
            ],
            "hi": [
                "Sach bolun toh aaj ka experience bahut kharab raha hai.",
                "Mera toh mood hi kharab ho gaya itni bekaar service se.",
            ],
        },
        "positive": {
            "en": [
                "Full marks to your support staff for the prompt follow up.",
                "I'm delighted with the attention your team has given me.",
            ],
            "hi": [
                "Aaj team ne kamaal ki help ki hai, shukriya!",
            ],
        },
    },
}
CONTEXT = {
    "en": [
        "I'm messaging from the same number I used in the app.",
        "Please reply here as I can't take calls during my shift.",
        "I can share a screenshot if you need to see what the app shows.",
        "I can see my details under the account tab if that helps.",
        "The store asked me to contact you directly through this chat.",
        "I handle the grocery shopping for everyone in our flat.",
        "I can send more details here if you need them to look this up.",
        "Could someone look into this and tell me what I should do next?",
        "I tried the help section first but couldn't find anything about this particular situation.",
        "The email address linked to my account is still active if you need to send instructions.",
        "Could you let me know how long it usually takes to handle a case like this?",
        "My last chat closed before I could save the reference number.",
        "You can look up my details using the mobile number on this account.",
        "I've already explained this on the helpline and they asked me to put it in writing.",
    ],
    "hi": [
        "Isi number se app mein login kiya hai, yahin reply kar dena.",
        "Office mein hoon toh abhi call nahi utha paunga. Chat pe bata do please.",
        "Agar screenshot chahiye toh bolna, phone mein save hai.",
        "Store waalon ne kaha tha ki seedha support se baat karo.",
        "App se hi message bhej raha hoon, thoda guide kar do please.",
        "Help section dekh liya par mere case ka answer nahi mila.",
        "Agar ticket banega toh uska number email kar dena please.",
        "Pichli chat apne aap band ho gayi thi isliye phir se message kar raha hoon.",
        "Meri behen ne bhi yehi account use kiya hai, details profile mein mil jayengi.",
        "Iska koi update mile toh please isi chat mein bhej dena.",
    ],
}


def load_scenarios(split):
    groups = {}
    for block in (ROOT / "scenarios" / f"{split}.txt").read_text(encoding="utf-8").strip().split("\n\n"):
        english, hinglish = block.split("\n[hinglish]\n")
        heading, *lines = english.splitlines()
        intent = heading.strip("[]")
        groups[intent, "en"] = lines
        groups[intent, "hi"] = hinglish.splitlines()
    return groups


def choose_entity(rng, base, extra):
    if extra and rng.random() < 0.24:
        return rng.choice(extra)
    return rng.choice(base)


def make_details(rng, split, lang, missing, order_code):
    products, cities = EXTRA[split]
    product = None if "product_name" in missing else choose_entity(rng, PRODUCTS, products)
    city = None if "city" in missing else choose_entity(rng, CITIES, cities)
    order = None if "order_id" in missing else order_code
    amount = None
    details = []
    # Vary how facts are embedded so labels like "Order ID:" are optional.
    combined = order and city and rng.random() < 0.6
    if combined:
        if lang == "hi":
            details.append(rng.choice([
                f"Mera order {order} hai, delivery {city} mein thi.",
                f"{city} wale order #{order} ke baare mein baat karni hai.",
                f"{city} mein mera order number {order} hai.",
            ]))
        else:
            details.append(rng.choice([
                f"I'm checking on order {order} for my address in {city}.",
                f"Can you pull up {order} for the {city} branch?",
                f"This is about my {city} order, reference {order}.",
                f"Writing from {city} about order #{order}.",
            ]))
    if order and not combined:
        details.append(rng.choice([
            f"Order ID: {order}.", f"It's order #{order}.", f"My order number is {order}.",
            f"Please check order {order}.", f"Order ref {order}.", f"Order no. {order}.",
            f"You'll find it under {order}.", f"Order {order}." if lang == "en" else f"Order ID {order} hai.",
        ]))
    if city and not combined:
        details.append(rng.choice([
            f"I'm in {city}.", f"My location is {city}.", f"This is for delivery in {city}.",
            f"I'm based in {city}.", f"Delivery city: {city}.", f"Writing from {city}.",
            f"The address is in {city}." if lang == "en" else f"Delivery {city} mein hai.",
        ]))
    if "amount_inr" not in missing:
        amount = rng.choice([99, 150, 249, 399, 500, 699, 1200, rng.randint(50, 2499)])
        if rng.random() < 0.65:
            amount = rng.randint(45, 1699)
        if rng.random() < 0.13:
            amount += rng.choice([0.5, 0.75, 0.99])
        grouping = "," if rng.random() < 0.55 else ""
        number = format(amount, grouping + (".2f" if isinstance(amount, float) else "d"))
        price = rng.choice([f"₹{number}", f"Rs. {number}", f"INR {number}",
                            f"{number} rupees", f"Rs {number}", f"₹ {number}"])
        details.append(rng.choice([
            f"The amount shown is {price}.", f"It's for {price}.", f"Amount: {price}.",
            f"The app shows {price}.", f"The total comes to {price}.",
            f"The amount is {price}." if lang == "en" else f"App mein {price} likha hai.",
        ]))
    rng.shuffle(details)
    return product, city, order, amount, details


def render_issue(pattern, product):
    if product is None:
        pattern = pattern.replace("pack of {p}", "pack").replace("packs of {p}", "packs")
        pattern = pattern.replace("the {p} pack", "the pack").replace("The {p} pack", "The pack")
        pattern = pattern.replace("Sticker par toh {p} likha hai", "Sticker par toh sahi naam hai")
        pattern = pattern.replace("Maine toh {p} mangwaya tha", "Maine toh kuch aur mangwaya tha")
    return pattern.format(p=product or "item")


def compose(rng, split, lang, sentiment, issue, details):
    parts = list(details)
    if sentiment != "neutral":
        tones = TONE[split][sentiment]
        options = tones[lang]
        parts.insert(rng.randrange(len(parts) + 1), rng.choice(options))
    parts.insert(rng.randrange(len(parts) + 1), issue)
    if rng.random() < 0.33:
        parts.insert(0, rng.choice(["Hi team,", "Hello,", "Hi,", "Hey support,", "Hi there,",
                                   "Hello support," if lang == "en" else "Namaste ji,"]))
    context = rng.sample(CONTEXT[lang], 3)
    target = rng.choices([30, 42, 54], weights=[6, 3, 1])[0]
    while len(" ".join(parts).split()) < target and context:
        parts.append(context.pop())
    return " ".join(parts)


def generate(split, rng, codes):
    groups = load_scenarios(split)
    rows = []
    per_intent = SIZES[split] // len(INTENTS)
    for intent in INTENTS:
        for lang, count in (("hi", per_intent * 2 // 5), ("en", per_intent * 3 // 5)):
            patterns = groups[intent, lang]
            sentiments = ["positive"] * (count // 5) + ["negative"] * (count * 2 // 5)
            sentiments += ["neutral"] * (count - len(sentiments))
            rng.shuffle(sentiments)
            for i, sentiment in enumerate(sentiments):
                # Include a few messages with no entity values and some with all four.
                missing = {name for name, rate in zip(FIELDS[2:], (0.24, 0.22, 0.41, 0.36))
                           if rng.random() < rate}
                if i == 0:
                    missing = set(FIELDS[2:])
                if i == 1:
                    missing = set()
                number = codes.pop()
                order_code = rng.choice([f"ORD{number}", f"OD-{number}", f"SM{number}",
                                         f"IN-{number}-A", str(number), f"Q{number}X"])
                product, city, order, amount, details = make_details(rng, split, lang, missing, order_code)
                issue = render_issue(patterns[i % len(patterns)], product)
                text = compose(rng, split, lang, sentiment, issue, details)
                output = dict(zip(FIELDS, (intent, sentiment, order, product, city, amount), strict=True))
                rows.append((lang, {"id": "", "input": text, "output": output}))
    rng.shuffle(rows)
    for index, (_, row) in enumerate(rows, 1):
        row["id"] = f"{split}-{index:04d}"
    return rows


def check(data):
    seen_text, seen_ids, seen_orders, seen_patterns = set(), set(), set(), set()
    for split, rows in data.items():
        for patterns in load_scenarios(split).values():
            for pattern in patterns:
                assert pattern not in seen_patterns and pattern.count("{p}") == 1, pattern
                seen_patterns.add(pattern)
        assert len(rows) == SIZES[split]
        assert Counter(row["output"]["intent"] for _, row in rows) == {
            intent: len(rows) // 8 for intent in INTENTS
        }
        assert sum(lang == "hi" for lang, _ in rows) == len(rows) * 2 // 5
        lengths = []
        for _, row in rows:
            text, out = row["input"], row["output"]
            lengths.append(len(text.split()))
            assert 30 <= lengths[-1] <= 120, row
            assert text.casefold() not in seen_text and row["id"] not in seen_ids, row
            seen_text.add(text.casefold())
            seen_ids.add(row["id"])
            assert tuple(out) == FIELDS and out["sentiment"] in {"neutral", "negative", "positive"}
            for field in ("product_name", "city", "order_id"):
                assert out[field] is None or out[field] in text, row
            if out["order_id"] is not None:
                assert out["order_id"] not in seen_orders
                seen_orders.add(out["order_id"])
            prices = re.findall(r"(?:₹|INR|Rs\.?)\s*([\d,]+(?:\.\d+)?)|([\d,]+(?:\.\d+)?) rupees", text)
            actual = [float((a or b).replace(",", "")) for a, b in prices]
            assert actual == ([] if out["amount_inr"] is None else [out["amount_inr"]]), row
        print(f"{split}: {len(rows)} rows, {min(lengths)}-{max(lengths)} words, 40% Hinglish")


def make_review(data, destination, rng):
    # Sample proportionally by language in each split and rotate through all eight intents.
    with destination.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "language", "input", *FIELDS, "review_status", "correction_notes"])
        for split, rows in data.items():
            size = 80 if split == "train" else 10
            for lang, count in (("en", size * 3 // 5), ("hi", size * 2 // 5)):
                offset = 0 if lang == "en" else size * 3 // 5
                categories = Counter(INTENTS[(i + offset) % len(INTENTS)] for i in range(count))
                for intent, n in categories.items():
                    pool = [row for code, row in rows if code == lang and row["output"]["intent"] == intent]
                    for row in rng.sample(pool, n):
                        values = [value if value is not None else "null" for value in row["output"].values()]
                        writer.writerow([row["id"], lang, row["input"], *values, "", ""])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--review", type=Path, help="Write a fresh 100-row review CSV")
    args = parser.parse_args()
    rng = random.Random(20261212)
    codes = rng.sample(range(100000, 999999), sum(SIZES.values()))
    data = {split: generate(split, rng, codes) for split in SIZES}
    check(data)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for split, rows in data.items():
        destination = args.output_dir / f"{split}.jsonl"
        content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for _, row in rows)
        files[destination] = content.encode("utf-8")
        if destination.exists() and destination.read_bytes() != files[destination]:
            parser.error(f"{destination} differs. Choose a fresh --output-dir to preserve edits.")
    if args.review and args.review.exists():
        parser.error("Choose a fresh review filename to preserve any manual notes.")
    for destination, content in files.items():
        if not destination.exists():
            with destination.open("xb") as stream:
                stream.write(content)
    if args.review:
        make_review(data, args.review, rng)


if __name__ == "__main__":
    main()

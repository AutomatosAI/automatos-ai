import sys, uuid
sys.path.insert(0, ".")
from core.workspaces.audit_clean import clean_details, json_safe
import json
for name, d in [("bigint", {"n": 10**5000}), ("collide", {1: "a", "1": "b"}), ("nulkey", {"a\x00": 1, "a": 2}), ("nested_set_mixed", {"s": {1, "a"}}), ("bytes", {"b": b"x"}), ("float_big", {"f": 1e308}), ("tuple_key", {(1,2): 1}), ("lone", {"x": "\ud800"})]:
    try:
        r = clean_details(d); json.dumps(r); print(name, "ok", str(r)[:80])
    except Exception as e:
        print(name, "RAISES", type(e).__name__, str(e)[:80])

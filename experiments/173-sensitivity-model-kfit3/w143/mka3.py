#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""mka3.py MENU OUT.jsonl TAG=PICK.json ... -- #173-02 (w143) second wave A3: picks (fin133 / fin143 solve assignment JSON)
as A8 eval lines on fit129 (menu.eval_mix: trunk levels + head / embedding donors on V2-3.00, "act": "a8g128")."""
import json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "tools", "search", "v3"))
import menu as MN  # noqa: E402

FIT = {"name": "fit129", "parts": {"c": "/data/q27/w129/slices/golden-fit129"}}


def main(menu, out, specs):
    M = MN.Menu.load(menu)
    with open(out, "w") as f:
        for s in specs:
            tag, p = s.split("=", 1); a = json.load(open(p))
            mx = M.eval_mix(a, "V2-3.00"); mx["act"] = "a8g128"
            if not mx["donors"]: del mx["donors"]
            f.write(json.dumps({"tag": tag, "mix": mx, "slices": [FIT],
                                "w143": {"block": "A3", "kind": "PICK", "pick": os.path.basename(p), "bpw_menu": M.bpw(a),
                                         "head": a.get(MN.HEAD), "emb": a.get(MN.EMB)}}) + "\n")
            print(f"{tag}: {M.bpw(a):.4f} bpw (menu), head {a.get(MN.HEAD)}, emb {a.get(MN.EMB)}, donors {list(mx.get('donors', {}))}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])

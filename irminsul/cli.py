# SPDX-License-Identifier: AGPL-3.0-or-later
"""irminsul — command-line interface.

    irminsul --db know.db remember "Alice prefers concise answers" --scope guild:1
    irminsul --db know.db grow --scope guild:1
    irminsul --db know.db query "what does alice like" --scope guild:1
    irminsul --db know.db preview --msg "who is alice?" --scope guild:1 --ctx 8192
"""
from __future__ import annotations

import argparse
import json

from .akasha import ModelInfo
from .engine import Engine


def main(argv=None):
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--db", default="irminsul.db", help="sqlite path (default: irminsul.db)")
    common.add_argument("--scope", default="default")
    ap = argparse.ArgumentParser(prog="irminsul", description="Holographic knowledge + context engine.")
    sub = ap.add_subparsers(dest="cmd")

    sub.add_parser("status", parents=[common])
    sub.add_parser("grow", parents=[common])
    sub.add_parser("export", parents=[common])
    sub.add_parser("reset", parents=[common])
    r = sub.add_parser("remember", parents=[common]); r.add_argument("text")
    q = sub.add_parser("query", parents=[common]); q.add_argument("text"); q.add_argument("-k", type=int, default=5)
    e = sub.add_parser("explain", parents=[common]); e.add_argument("concept", help="branch_id (see status/export)")
    f = sub.add_parser("fact", parents=[common]); f.add_argument("subject"); f.add_argument("relation"); f.add_argument("object")
    a = sub.add_parser("ask", parents=[common]); a.add_argument("subject"); a.add_argument("relation")
    p = sub.add_parser("preview", parents=[common]); p.add_argument("--msg", required=True)
    p.add_argument("--ctx", type=int, default=8192); p.add_argument("--used", type=int, default=0)
    b = sub.add_parser("budget", parents=[common]); b.add_argument("--ctx", type=int, default=8192); b.add_argument("--used", type=int, default=0)

    args = ap.parse_args(argv)
    if not args.cmd:
        ap.print_help(); return
    eng = Engine(args.db)
    scope = args.scope
    try:
        if args.cmd == "status":
            print(json.dumps(eng.status(scope), indent=2))
        elif args.cmd == "grow":
            print(eng.grow(scope))
        elif args.cmd == "remember":
            print("stored" if eng.remember(args.text, scope) else "blocked by immunity")
        elif args.cmd == "query":
            for sim, br in eng.query(args.text, scope, k=args.k):
                print(f"{sim:.3f}  {br.label[:70]!r}  (evidence {br.evidence}, vol {br.volatility})")
        elif args.cmd == "explain":
            for br in eng.tree.branches(scope):
                if br.branch_id == args.concept:
                    print(json.dumps(br.summary(), indent=2)); break
            else:
                print("no such branch in scope")
        elif args.cmd == "fact":
            print("stored" if eng.add_fact(args.subject, args.relation, args.object, scope) else "blocked")
        elif args.cmd == "ask":
            rows = eng.ask(args.subject, args.relation, scope)
            print("\n".join(f"{o}  (evidence {ev})" for o, ev in rows) or "unknown")
        elif args.cmd == "preview":
            res = eng.augment(args.msg, scope, model=ModelInfo(context_window=args.ctx), used_tokens=args.used)
            print(f"budget={res.budget} tokens, used={res.used_tokens}, "
                  f"foreground={len(res.foreground)} ambient={len(res.ambient)} suppressed={res.suppressed}\n")
            print(res.card or "(nothing to inject)")
        elif args.cmd == "budget":
            print(f"{eng.akasha.budget(ModelInfo(context_window=args.ctx), args.used)} tokens")
        elif args.cmd == "export":
            print(json.dumps(eng.export(scope), indent=2, ensure_ascii=False))
        elif args.cmd == "reset":
            eng.reset(scope); print("reset")
        else:
            ap.print_help()
    finally:
        eng.close()


if __name__ == "__main__":
    main()

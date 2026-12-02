"""CPU-only, < 10 s: a client that sends a tool call back with its arguments in another order keeps the prompt cache
([cache-exact], server/app.py turn_key_sem).

  python tests/test_cache_exact.py                    # Flash-Next tokenizer (models/Qwen3.8-Flash-Next-QE-INT4)
  QE_CE_MODEL=/path QE_CE_TMPL=/path/t.jinja python tests/test_cache_exact.py

Checks: turn_key_sem on its own (order of parameters and of JSON keys, number spelling, what must not match);
the two-turn flow through Generator.prompt: a reply whose tool-call arguments come back reordered (top level and inside
an object value, also with several calls) encodes as the generated ids, while without the semantic key it would not;
a changed value, name or parameter set does not match; the semantic map stays bounded."""
import collections
import copy
import json
import os
import sys
import tempfile
import threading
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "server"))
os.environ.setdefault("QE_DIAG_LOG", os.path.join(tempfile.mkdtemp(prefix="qe_ce_"), "diag.log"))
_nv = types.ModuleType("pynvml")
_nv.nvmlInit = lambda: (_ for _ in ()).throw(RuntimeError("no NVML"))
sys.modules.setdefault("pynvml", _nv)

import app  # noqa: E402
from content_markers import Markers  # noqa: E402
from model_profile import Profile  # noqa: E402

ROOT = os.path.join(HERE, "..")
MODEL = os.environ.get("QE_CE_MODEL") or os.path.join(ROOT, "models", "Qwen3.8-Flash-Next-QE-INT4")
TMPL = os.environ.get("QE_CE_TMPL") or os.path.join(ROOT, "server/templates/qwen38_syssafe.jinja")

TOOLS = [{"type": "function", "function": {"name": "write_file", "description": "Write a file",
          "parameters": {"type": "object", "required": ["path", "content"],
                         "properties": {"path": {"type": "string"}, "content": {"type": "string"},
                                        "opts": {"type": "object"}, "mode": {"type": "number"}}}}},
         {"type": "function", "function": {"name": "terminal", "description": "Run a command",
          "parameters": {"type": "object", "required": ["command"],
                         "properties": {"command": {"type": "string"}, "timeout": {"type": "number"},
                                        "background": {"type": "boolean"}}}}}]


def make_gen():
    prof = Profile(MODEL)
    g = app.Generator.__new__(app.Generator)
    g.profile = prof
    g.tok, tj, _ = prof.tokenizer()
    g.tmpl = app.Template(TMPL)
    g.marks = Markers(g.tok, tj)
    g.seg_cache, g.seg_tokens = collections.OrderedDict(), 0
    g.gen_turns, g.turns, g.seg_lock = collections.OrderedDict(), collections.OrderedDict(), threading.Lock()
    g.im_start = g.tok.token_to_id("<|im_start|>")
    g.im_start_user = g.tok.encode("<|im_start|>user", add_special_tokens=False).ids
    g.im_end_nl = g.tok.encode("<|im_end|>\n", add_special_tokens=False).ids
    g.vision = types.SimpleNamespace(expand=lambda ids, raw: (ids, types.SimpleNamespace(shape=(len(raw),)), None, 0))
    g.vision_lock = threading.Lock()
    g.args = types.SimpleNamespace(merge_system=1, drop_empty_turns=0, sort_tools=1)
    return g


def ids_of(g, msgs):
    return list(g.prompt(copy.deepcopy(msgs), copy.deepcopy(TOOLS), {})[0])


def call_xml(name, params):
    return ("<tool_call>\n<function=%s>\n" % name +
            "".join("<parameter=%s>\n%s\n</parameter>\n" % kv for kv in params) + "</function>\n</tool_call>")


def unit():
    K = app.turn_key_sem
    a = "x <tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n<parameter=b>\nhi there\n</parameter>\n</function>\n</tool_call>"
    b = "x <tool_call><function=f><parameter=b>\nhi there\n</parameter><parameter=a>\n1\n</parameter></function></tool_call>"
    assert K("no call here") is None
    assert K(a) is not None and K(a) == K(b), "parameter order"
    assert K(a) != app.turn_key(a), "own key space"
    assert K(a) != K(a.replace("hi there", "hi there!")), "value changed"
    assert K(a) != K(a.replace("<function=f>", "<function=g>")), "name changed"
    assert K(a) != K(a.replace("<parameter=a>", "<parameter=c>")), "parameter renamed"
    o1 = call_xml("f", [("o", '{"x": 1, "y": [1, {"q": 2, "p": "<b>"}]}')])
    o2 = call_xml("f", [("o", '{"y": [1, {"p": "\\u003cb\\u003e", "q": 2}], "x": 1}')])
    assert K(o1) == K(o2), "JSON key order / escapes inside an object value"
    assert K(o1) != K(call_xml("f", [("o", '{"y": [{"q": 2, "p": "<b>"}, 1], "x": 1}')])), "array order is data"
    assert K(call_xml("f", [("n", "1.50")])) == K(call_xml("f", [("n", "1.5")])), "number spelling"
    assert K(call_xml("f", [("s", "x")])) != K(call_xml("f", [("s", '"x"')])), "text vs a JSON string literal"
    assert K(call_xml("f", [("a", "1"), ("a", "2")])) is None, "duplicate parameter"
    assert K("<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\nstray\n</function>\n</tool_call>") is None
    assert K("<tool_call>\n<function=f>\n<parameter=a>\n1\n</function>\n</tool_call>") is None, "unclosed parameter"
    two1 = "t" + call_xml("f", [("a", "1"), ("b", "2")]) + "\n" + call_xml("g", [("c", "3"), ("d", "4")])
    two2 = "t" + call_xml("f", [("b", "2"), ("a", "1")]) + "\n" + call_xml("g", [("d", "4"), ("c", "3")])
    two3 = "t" + call_xml("g", [("c", "3"), ("d", "4")]) + "\n" + call_xml("f", [("a", "1"), ("b", "2")])
    assert K(two1) == K(two2), "each call's parameters"
    assert K(two1) != K(two3), "call order is kept"
    print("unit: ok")


def flow():
    g = make_gen()
    tok = g.tok
    t1 = [{"role": "system", "content": "You are an agent."}, {"role": "user", "content": "save the notes"}]
    p1 = ids_of(g, t1)
    gp = tok.encode("<|im_start|>assistant\n<think>\n", add_special_tokens=False).ids
    assert p1[-len(gp):] == gp, "generation prompt"
    calls = [("write_file", [("path", "notes/a.md"), ("content", "# Notes\n\nline one\nline two"),
                             ("opts", '{"mode": "w", "backup": true, "tags": ["x", "y"]}'), ("mode", "420")]),
             ("terminal", [("command", "ls -la notes"), ("timeout", "30"), ("background", "false")])]
    reply = "Saving the file.\n</think>\n\n" + "\n".join(call_xml(n, ps) for n, ps in calls)
    out = tok.encode(reply, add_special_tokens=False).ids
    assert tok.decode(out, skip_special_tokens=False) == reply
    content = reply.split("</think>\n\n", 1)[1]
    parsed = app.parse_tool_calls(content, TOOLS)
    assert [c["name"] for c in parsed] == ["write_file", "terminal"] and parsed[0]["arguments"]["mode"] == 420

    def history(args_order, value_change=None):
        tcs = []
        for i, c in enumerate(parsed):
            a = dict(c["arguments"])
            if value_change and i == 0:
                a.update(value_change)
            ks = args_order(list(a))
            a = {k: a[k] for k in ks}
            if isinstance(a.get("opts"), dict):  # the client re-serializes nested objects in its own order too
                a["opts"] = {k: a["opts"][k] for k in reversed(list(a["opts"]))}
            # (the request handler parses an OpenAI client's JSON-string arguments into this dict before prompt())
            tcs.append({"id": f"c{i}", "type": "function",
                        "function": {"name": c["name"], "arguments": json.loads(json.dumps(a, ensure_ascii=False))}})
        return t1 + [{"role": "assistant", "content": "", "reasoning_content": "Saving the file.", "tool_calls": tcs},
                     {"role": "tool", "tool_call_id": "c0", "content": "written"},
                     {"role": "tool", "tool_call_id": "c1", "content": "a.md"}]

    want = p1 + out
    n = len(want)
    same = history(lambda ks: ks)
    rev = history(lambda ks: ks[::-1])
    g.remember_turn(p1, out)
    assert ids_of(g, same)[:n] == want, "same order (exact key; nested object reordered by the client)"
    got = ids_of(g, rev)
    assert got[:n] == want, ("reordered arguments not matched", app.lcp_len(got, want), n)
    # without the semantic key (the old server) the reordered history tokenizes as the client's text
    g0 = make_gen()
    g0.remember_turn(p1, out)
    keep = app.turn_key_sem
    try:
        app.turn_key_sem = lambda text: None
        g0.gen_sem = None
        old = ids_of(g0, rev)
    finally:
        app.turn_key_sem = keep
    assert old[:n] != want and app.lcp_len(old, want) < n - 8, "the test would not see the fix"
    # a different value / an extra parameter: the client's own text
    for name, h in (("value", history(lambda ks: ks[::-1], {"path": "notes/b.md"})),
                    ("extra", history(lambda ks: ks[::-1], {"encoding": "utf-8"}))):
        g2 = make_gen()
        g2.remember_turn(p1, out)
        x = ids_of(g2, h)
        assert x[:n] != want, name
    # the semantic map is bounded by the turn store
    for i in range(3000):
        g.remember_turn(p1, tok.encode(call_xml("terminal", [("command", f"echo {i}")]), add_special_tokens=False).ids)
    assert len(g.gen_sem) <= 2 * len(g.gen_turns) + 1024, (len(g.gen_sem), len(g.gen_turns))
    print(f"flow: ok ({n} tokens reused with reordered arguments; old server reused {app.lcp_len(old, want)})")


if __name__ == "__main__":
    unit()
    flow()
    print("PASS")

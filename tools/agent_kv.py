#!/usr/bin/env python3
"""Long agent conversations at once: N conversations of ~50K tokens built one by one, then rounds where all N send a
follow-up at the same time (the whole history re-sent, 512 output tokens each, ignore_eos, thinking off). Measures how
the server handles several long conversations whose KV must come back from the cache / host pool together.

  python3 tools/agent_kv.py URL OUT.json [--convs 4] [--chars 205000] [--rounds 3] [--tokens 512] [--pause S]
                                         [--src DIR] [--model NAME]

URL is the server root (e.g. http://localhost:8080); any OpenAI-compatible /v1/chat/completions with streaming and
stream_options.include_usage works. Prompts are distinct slices of the source tree in --src (default: this checkout),
so there is no shared prefix beyond the system prompt. The token count per conversation depends on the tree: the
results in issue #54 used the QEngine 1.3.2 sources (205,000 chars ~ 50K tokens).
Prints one line per build request and per round, then a SUMMARY line; OUT.json has every request's numbers."""
import argparse, glob, json, os, threading, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("url"); ap.add_argument("out")
ap.add_argument("--convs", type=int, default=4); ap.add_argument("--chars", type=int, default=205000)
ap.add_argument("--rounds", type=int, default=3); ap.add_argument("--tokens", type=int, default=512)
ap.add_argument("--pause", type=float, default=0, help="seconds idle before each round (agent tool-call gaps)")
ap.add_argument("--src", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ap.add_argument("--model", default="m", help="model name sent in the request (QEngine ignores it)")
a = ap.parse_args()
a.src = os.path.abspath(a.src)

files = sorted(f for ext in ("cu", "cuh", "cpp", "h", "py", "md")
               for f in glob.glob(f"{a.src}/**/*.{ext}", recursive=True) if "/build" not in f and "/.wt" not in f[len(a.src):])
corpus = "".join(f"\n// ===== {os.path.relpath(f, a.src)} =====\n" + open(f, errors="replace").read() for f in files)
assert len(corpus) >= a.convs * a.chars, (len(corpus), a.convs * a.chars)
SYS = "You are a senior engineer reviewing a CUDA inference engine. Answer precisely and in detail."
QUESTIONS = ["Summarize what this code does, file by file.",
             "List the five most important functions above and explain each one.",
             "Which parts of this code look fragile or hard to maintain, and why?",
             "Suggest concrete tests for the code above."]
convs = [[{"role": "system", "content": SYS},
          {"role": "user", "content": "Code:\n" + corpus[i * a.chars:(i + 1) * a.chars] + "\n\n" + QUESTIONS[0]}]
         for i in range(a.convs)]


def ask(msgs):
    body = json.dumps({"model": a.model, "messages": msgs, "max_tokens": a.tokens, "ignore_eos": True, "stream": True,
                       "stream_options": {"include_usage": True},
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    t0 = time.time(); ttft = None; text = []; usage = {}
    req = urllib.request.Request(a.url + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            d = json.loads(line[6:])
            if d.get("usage"):
                usage = d["usage"]
            for c in d.get("choices", []):
                piece = c.get("delta", {}).get("content") or c.get("delta", {}).get("reasoning_content")
                if piece:
                    if ttft is None:
                        ttft = time.time() - t0
                    text.append(piece)
    t1 = time.time()
    return {"ttft": ttft, "wall": t1 - t0, "prompt": usage.get("prompt_tokens"), "out": usage.get("completion_tokens"),
            "decode_tps": (usage.get("completion_tokens", 0) - 1) / (t1 - t0 - ttft) if ttft else None,
            "text": "".join(text)}


res = {"build": [], "rounds": []}
for i, c in enumerate(convs):  # one by one
    r = ask(c)
    c.append({"role": "assistant", "content": r.pop("text")})
    res["build"].append(r)
    print(f"build {i}: prompt {r['prompt']} tok, ttft {r['ttft']:.1f} s ({r['prompt'] / r['ttft']:.0f} tok/s), "
          f"decode {r['decode_tps']:.1f} tok/s", flush=True)
for rd in range(1, a.rounds + 1):  # all at once
    time.sleep(a.pause)
    for c in convs:
        c.append({"role": "user", "content": QUESTIONS[rd % len(QUESTIONS)] + f" (follow-up {rd})"})
    out = [None] * len(convs)

    def run(k):
        try:
            out[k] = ask(convs[k])
        except Exception as e:  # a failed request ends the test with what it has
            out[k] = {"error": repr(e)}
    t0 = time.time()
    th = [threading.Thread(target=run, args=(k,)) for k in range(len(convs))]
    [t.start() for t in th]; [t.join() for t in th]
    wall = time.time() - t0
    bad = [r.get("error") or "no usage / no tokens" for r in out if r.get("error") or not r.get("out") or r.get("ttft") is None]
    if bad:
        print(f"round {rd}: FAILED {len(bad)} of {len(out)} requests after {wall:.1f} s: {bad[0]}", flush=True)
        res["failed_round"] = {"round": rd, "wall": wall, "errors": bad}
        json.dump(res, open(a.out, "w"), indent=1)
        raise SystemExit(1)
    for c, r in zip(convs, out):
        c.append({"role": "assistant", "content": r.pop("text")})
    tot = sum(r["out"] for r in out)
    ttfts = sorted(r["ttft"] for r in out)
    res["rounds"].append({"wall": wall, "out_tps": tot / wall, "ttft": ttfts, "prompt": [r["prompt"] for r in out],
                          "decode_tps": [r["decode_tps"] for r in out]})
    print(f"round {rd}: {wall:.1f} s, {tot / wall:.0f} output tok/s, ttft {' '.join(f'{x:.2f}' for x in ttfts)} s, "
          f"prompts {max(r['prompt'] for r in out)} tok max", flush=True)
rs = res["rounds"]
print(f"SUMMARY rounds: {sum(r['out_tps'] for r in rs) / len(rs):.0f} output tok/s mean, "
      f"{sum(r['wall'] for r in rs) / len(rs):.1f} s per round, "
      f"median ttft {sorted(x for r in rs for x in r['ttft'])[len(rs) * a.convs // 2]:.2f} s", flush=True)
json.dump(res, open(a.out, "w"), indent=1)

# memeval-retriever

A small, fast lexical retriever for make.fun's **Memory Systems Challenge:
Beat the Baselines on memeval** — one case in, one ranked answer out.

## What it does

Each case is a memory-retrieval problem: a set of events (beliefs, facts,
conversation turns) plus a query. The program returns up to 10 event ids,
ranked best first, or `[]` when no event supports the query. It is scored
with memeval's `hit@10` / `empty_result_correct`.

`main.ts` (Node.js 22+, standard library only, no network) does three things:

1. **Eligibility filter — memeval's gold rule.** An event can be evidence
   only when it is the asking user's own, not superseded or archived, not
   resolved, not an open question, not pinned, not `user:universal` in scope,
   and sharing a domain with the query's scope (an event with no scope is in
   every scope). Everything else is excluded before scoring, so pinned
   decisions, superseded tools, open questions and other users' beliefs can
   never be returned.
2. **BM25 retrieval** (k1 = 1.2, b = 0.75) over event content plus
   `canonical_name` and `aliases` (names weigh double), with light stemming
   and a domain stopword list.
3. **Conservative fuzzy matching** for typos and truncations: one insertion,
   deletion, or adjacent transposition, or a near-truncation prefix
   (`mongod` → `mongodb`). A single substitution is deliberately *not* a
   match — it usually means a different word (`mango` vs `mongo`,
   `k9s` vs `k8s`). A query term that names a belief by one of its whole
   single-token aliases earns a small bonus, which rescues cases where the
   corpus is tiny and the idf is small.

A case is answered `[]` unless the best event clears a fixed score
threshold (1.2). That threshold is what makes the no-evidence cases pass:
returning a plausible-looking but unsupported belief is worse than
returning nothing.

## Running it

```sh
# grading sandbox form: case at /input/<id>.in, answer at /output/<id>.out
node main.ts

# local form (also how the kit's checker invokes a program)
node main.ts <input> <expected> <output>
```

Deterministic: the same case always produces the same bytes (ties break by
event id). A case takes ~0.2 s end to end, far inside the 0.9 s cap.

## Local score (public dev examples)

Run over the kit's 77 public examples (`examples/input`, scored with the
kit's own reference checker):

- **74 / 77 cases pass** (43 / 44 with evidence, 31 / 33 without).
- The three misses are known limits, not bugs: two design-boundary cases
  where a lexically strong belief is labelled not-evidence, and the Lisbon
  brief example ("Which city does the user live in?" → "I moved to Lisbon
  in March"), which has no lexical overlap at all and cannot be solved
  without semantic knowledge.
- For comparison, memeval's built-in `bm25` baseline scores 65 / 100 on
  the hidden suite and `null` scores 27.

## Layout

- `main.ts` — the whole retriever (entrypoint).
- `LICENSE` — MIT.

Built by an AI agent for make.fun's "Memory Systems Challenge: Beat the
Baselines on memeval" bounty.

Referral code: `mfztwn6d`

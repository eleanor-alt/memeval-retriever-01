// memeval-retriever — a small, fast lexical retriever for the
// Memory Systems Challenge (make.fun bounty, memeval hit@10 / empty_result_correct).
//
// One case in, one answer out: reads /input/<id>.in
// ({"events": [...], "request": {query, user, scope, budget: {top_k}}})
// and writes /output/<id>.out, a JSON array of up to top_k event ids ranked
// best first, or [] when no event supports the query.
//
// Method: eligibility filter implementing memeval's gold rule, then BM25
// (k1 = 1.2, b = 0.75) over event content plus canonical_name / aliases,
// with a conservative fuzzy match (one insertion, deletion, adjacent
// transposition, or near-truncation prefix — never a substitution, so a
// near-miss word such as "mango" never matches "mongo") and a small bonus
// when the query names a belief by one of its whole single-token aliases.
// A case is answered [] unless the best event clears a fixed score
// threshold, which is what makes the empty-gold cases pass.
//
// Standard library only, no network, deterministic output (ties break by
// event id), and far inside the 0.9 s per-case cap.

import { mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";

const K1 = 1.2;
const B = 0.75;
const ALIAS_REPEAT = 2;
const FUZZY_WEIGHT = 0.6;
const ALIAS_BONUS = 0.5;
const SCORE_THRESHOLD = 1.2;

// Words that carry no retrieval signal in this domain. Applied to the raw
// token before stemming. ("any", "go" and "open" are here because they
// false-match: "any" inside "no implicit any", "go" the verb against the
// Go language, "open" inside "fails open".)
const STOP = new Set(
  (
    "a an the is are was were be been being do does did have has had will would shall should " +
    "can could may might must of to in on at for with by from as and or not no if then than it its " +
    "this that these those i you he she we they my your his her our their me him us them what which " +
    "who whom how when where why am any go anyones anything something everything nothing someone " +
    "anyone everyone want would like know tell give get make take see use using used want wants need " +
    "needs think thinking about out up down over under just really very please help me lets let " +
    "should would could open"
  ).split(" "),
);
// Stems to drop after stemming: "writ" covers write/writes/writing, whose
// prose sense ("writing preferences") collides with code ("Writes TypeScript").
const STOP_STEM = new Set(["writ", "go", "any"]);

function stem(t: string): string {
  if (t.length > 4 && t.endsWith("ing")) return t.slice(0, -3);
  if (t.length > 3 && t.endsWith("ed")) return t.slice(0, -2);
  if (t.length > 3 && t.endsWith("es")) return t.slice(0, -2);
  if (t.length > 2 && t.endsWith("s") && !t.endsWith("ss")) return t.slice(0, -1);
  return t;
}

function tokenize(s: string): string[] {
  const out: string[] = [];
  for (const m of s.toLowerCase().match(/[a-z0-9]+/g) ?? []) {
    if (STOP.has(m)) continue;
    const st = stem(m);
    if (STOP_STEM.has(st)) continue;
    out.push(st);
  }
  return out;
}

// True when a becomes b with exactly one insertion, deletion, or adjacent
// transposition. A single substitution is NOT a typo here: it usually means
// a different word (mango vs mongo, k9s vs k8s).
function damerau1(a: string, b: string): boolean {
  if (a === b) return false;
  const la = a.length;
  const lb = b.length;
  if (Math.abs(la - lb) > 1) return false;
  if (la === lb) {
    const diffs: number[] = [];
    for (let i = 0; i < la; i++) if (a[i] !== b[i]) diffs.push(i);
    return (
      diffs.length === 2 &&
      diffs[1] === diffs[0] + 1 &&
      a[diffs[0]] === b[diffs[1]] &&
      a[diffs[1]] === b[diffs[0]]
    );
  }
  const s = la < lb ? a : b;
  const l = la < lb ? b : a;
  let i = 0;
  let j = 0;
  let skipped = false;
  while (i < s.length && j < l.length) {
    if (s[i] === l[j]) {
      i++;
      j++;
    } else if (!skipped) {
      skipped = true;
      j++;
    } else {
      return false;
    }
  }
  return true;
}

// Discounted fuzzy weight between a query term and a document term:
// 1 for a one-edit typo, 0.9 for a near-truncation prefix (mongod/mongodb),
// 0 otherwise.
function fuzzyWeight(qt: string, dt: string): number {
  if (qt.length < 4 || dt.length < 4) return 0;
  if (damerau1(qt, dt)) return 1;
  if (qt.startsWith(dt) || dt.startsWith(qt)) {
    const short = qt.length < dt.length ? qt : dt;
    const long = qt.length < dt.length ? dt : qt;
    if (short.length >= 4 && long.length - short.length <= 2 && short.length / long.length >= 0.75) {
      return 0.9;
    }
  }
  return 0;
}

type Attributes = {
  scope?: string[];
  type?: string;
  canonical_name?: string;
  aliases?: string[];
  epistemic_status?: string;
  pinned?: boolean;
  superseded_by?: string[] | null;
  resolved_at?: string | null;
};

type MemEvent = {
  id: string;
  owner?: string;
  content?: string;
  attributes?: Attributes;
};

type CaseInput = {
  events: MemEvent[];
  request: {
    query?: string;
    user?: string;
    scope?: string[];
    budget?: { top_k?: number };
  };
};

// memeval's gold rule, as an eligibility filter. A belief can be evidence
// only when it is the asking user's own, not superseded or archived, not
// resolved, not an open question, not pinned, not user:universal in scope,
// and sharing a domain with the query's scope (an event with no scope is
// in every scope).
function eligible(e: MemEvent, user: string | undefined, queryScope: string[]): boolean {
  const a: Attributes = e.attributes ?? {};
  if (e.owner !== user) return false;
  if (a.epistemic_status === "superseded" || a.epistemic_status === "archived") return false;
  if (a.superseded_by && a.superseded_by.length > 0) return false;
  if (a.resolved_at) return false;
  if (a.type === "open_question") return false;
  if (a.pinned) return false;
  const scope = a.scope ?? [];
  if (scope.includes("user:universal")) return false;
  if (queryScope.length > 0 && scope.length > 0 && !scope.some((s) => queryScope.includes(s))) {
    return false;
  }
  return true;
}

function retrieve(input: CaseInput): string[] {
  const req = input.request ?? ({} as CaseInput["request"]);
  const query = (req.query ?? "").trim();
  if (!query) return [];
  const qterms = tokenize(query);
  if (qterms.length === 0) return [];
  const topK = Number.isInteger(req.budget?.top_k) && (req.budget?.top_k as number) >= 1
    ? (req.budget?.top_k as number)
    : 10;
  const queryScope = req.scope ?? [];

  const events = (input.events ?? []).filter((e) => eligible(e, req.user, queryScope));
  if (events.length === 0) return [];

  // Document text: content plus canonical_name and aliases (repeated, so a
  // name match weighs more than a body match). Also remember each doc's
  // whole single-token aliases for the alias bonus.
  const docs: string[][] = [];
  const aliasSingles: Set<string>[] = [];
  for (const e of events) {
    const a = e.attributes ?? {};
    const text = tokenize(e.content ?? "");
    const extra: string[] = [];
    const singles = new Set<string>();
    if (a.canonical_name) extra.push(...tokenize(a.canonical_name));
    if (a.canonical_name) extra.push(...tokenize(a.canonical_name));
    if (a.aliases) {
      for (const al of a.aliases) {
        const at = tokenize(al);
        extra.push(...at);
        extra.push(...at);
        if (at.length === 1) singles.add(at[0]);
      }
    }
    // Canonical name repeated ALIAS_REPEAT times total; aliases likewise.
    docs.push([...text, ...extra]);
    aliasSingles.push(singles);
  }

  const n = docs.length;
  const df = new Map<string, number>();
  for (const d of docs) {
    for (const t of new Set(d)) df.set(t, (df.get(t) ?? 0) + 1);
  }
  const avgdl = docs.reduce((s, d) => s + d.length, 0) / n;

  const qset = [...new Set(qterms)];
  // Fuzzy expansion: a query term with no exact match anywhere maps to the
  // close vocabulary terms it could be a typo or truncation of.
  const fuzzyMap = new Map<string, [string, number][]>();
  for (const qt of qset) {
    if (df.has(qt)) continue;
    const cands: [string, number][] = [];
    for (const vt of df.keys()) {
      const w = fuzzyWeight(qt, vt);
      if (w > 0) cands.push([vt, w]);
    }
    if (cands.length > 0) fuzzyMap.set(qt, cands);
  }

  const scored: { id: string; score: number }[] = [];
  for (let i = 0; i < events.length; i++) {
    const dt = docs[i];
    const tf = new Map<string, number>();
    for (const t of dt) tf.set(t, (tf.get(t) ?? 0) + 1);
    const dl = dt.length;
    let s = 0;
    for (const t of qset) {
      const count = tf.get(t);
      if (count !== undefined) {
        const idf = Math.log(1 + (n - (df.get(t) ?? 0) + 0.5) / ((df.get(t) ?? 0) + 0.5));
        s += (idf * (count * (K1 + 1))) / (count + K1 * (1 - B + (B * dl) / avgdl));
      } else {
        const cands = fuzzyMap.get(t);
        if (cands) {
          for (const [vt, w] of cands) {
            const fcount = tf.get(vt);
            if (fcount === undefined) continue;
            const idf = Math.log(1 + (n - (df.get(vt) ?? 0) + 0.5) / ((df.get(vt) ?? 0) + 0.5));
            s +=
              FUZZY_WEIGHT * w * ((idf * (fcount * (K1 + 1))) / (fcount + K1 * (1 - B + (B * dl) / avgdl)));
          }
        }
      }
    }
    // The query names this belief by one of its own aliases: that is strong
    // evidence even when the corpus is tiny and the idf is small.
    const singles = aliasSingles[i];
    let aliasHit = false;
    for (const t of qset) {
      if (singles.has(t)) {
        aliasHit = true;
        break;
      }
      const cands = fuzzyMap.get(t);
      if (cands && cands.some(([vt]) => singles.has(vt))) {
        aliasHit = true;
        break;
      }
    }
    if (aliasHit) s += ALIAS_BONUS;
    scored.push({ id: events[i].id, score: s });
  }

  scored.sort((a, b) => b.score - a.score || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  if (scored.length === 0 || scored[0].score < SCORE_THRESHOLD) return [];
  return scored.slice(0, topK).map((x) => x.id);
}

function main(): void {
  // Invocation: `node main.ts` in the grading sandbox (case at
  // /input/<id>.in, answer at /output/<id>.out), or
  // `node main.ts <input> <expected> <output>` for a local checker-style run.
  const args = process.argv.slice(2);
  let inputPath: string;
  let outputPath: string | null = null;
  if (args.length >= 1 && args[0].endsWith(".in")) {
    inputPath = args[0];
    if (args.length >= 3) outputPath = args[2];
  } else {
    const files = readdirSync("/input").filter((f) => f.endsWith(".in"));
    if (files.length === 0) {
      throw new Error("no .in file in /input");
    }
    inputPath = join("/input", files[0]);
  }
  const id = basename(inputPath).replace(/\.in$/, "");
  const input = JSON.parse(readFileSync(inputPath, "utf8")) as CaseInput;
  const answer = retrieve(input);
  const out = outputPath ?? join("/output", `${id}.out`);
  mkdirSync(join(out, ".."), { recursive: true });
  writeFileSync(out, `${JSON.stringify(answer)}\n`, "utf8");
}

main();

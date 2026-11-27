// ---- Ask a PDF: document structure, hybrid retrieval, reading, and answer phrasing ----
// No DOM access here; the page passes in `embed(texts)` and `qa(question, context)`.

const BULLET = /^[•●▪◦‣∙·*\-–]\s*/;
const isBullet = l => BULLET.test(l);
function isHeading(l) {
  if (l.length < 3 || l.length > 48 || isBullet(l) || /[.,;:]$/.test(l)) return false;
  const letters = l.replace(/[^A-Za-z]/g, "");
  if (letters.length < 3) return false;
  const upper = letters.replace(/[^A-Z]/g, "").length / letters.length;
  if (upper > 0.85) return true;                                   // SKILLS, WORK EXPERIENCE
  return /^(\d+(\.\d+)*\.?\s+)?[A-Z][\w&'/-]*(\s+[\w&'/-]+){0,4}$/.test(l) && l.split(/\s+/).length <= 5
    && !/\d{4}/.test(l);                                           // Overview, 2.1 Answering a question
}

// Split the document into sections (by heading) and entries (a header line followed by bullets).
// Pages are separated by a form feed ("\f"), so each passage knows which page it starts on.
function structure(text, maxChars = 900) {
  const blocks = []; let section = "", cur = null, prevKind = "start", prevLine = "", page = 1;
  const push = () => { if (cur && cur.lines.length) blocks.push(cur); cur = null; };
  for (const raw of text.split("\n")) {
    if (raw.includes("\f")) page++;
    const l = raw.replace(/\s+/g, " ").trim();
    if (!l) continue;
    if (isHeading(l)) { push(); section = l; prevKind = "heading"; prevLine = l; continue; }
    const bullet = isBullet(l);
    const continuation = !bullet && (prevKind === "bullet" || prevKind === "cont") &&
      (/^[a-z(]/.test(l) || !/[.)!?]$/.test(prevLine));
    const newEntry = !bullet && !continuation && (prevKind === "bullet" || prevKind === "cont");
    if (!cur || newEntry) { push(); cur = { section, lines: [], page }; }
    cur.lines.push(l);
    prevKind = bullet ? "bullet" : continuation ? "cont" : "line"; prevLine = l;
  }
  push();
  // Turn blocks into passages; long blocks are split on line boundaries with the entry header repeated.
  const passages = [];
  blocks.forEach((b, bi) => {
    const body = b.lines.join("\n");
    const prefix = b.section ? b.section + "\n" : "";
    if (body.length <= maxChars) { passages.push({ text: prefix + body, section: b.section, block: bi, page: b.page }); return; }
    const header = isBullet(b.lines[0]) ? "" : b.lines[0];
    let buf = [];
    const flush = () => { if (buf.length) passages.push({ text: prefix + (header && buf[0] !== header ? header + "\n" : "") + buf.join("\n"), section: b.section, block: bi, page: b.page }); };
    for (const l of b.lines) {
      if (buf.join("\n").length + l.length > maxChars && buf.length) { flush(); buf = buf.slice(-1); }
      // split very long single lines on sentence ends
      if (l.length > maxChars) { for (const s of l.match(/[^.!?]+[.!?]*\s*/g) || [l]) { if (buf.join(" ").length + s.length > maxChars && buf.length) { flush(); buf = []; } buf.push(s.trim()); } }
      else buf.push(l);
    }
    flush();
  });
  return { passages, blocks };
}

// ---- keyword side of the hybrid search (BM25 over lightly stemmed tokens) ----
const STOP = new Set("a an the of to in on at for from by with and or is are was were be been do does did he she they it his her their its this that these those what which who whom whose when where why how i you we me my your our as about into than then there here can could would should will has have had not no yes any all some much many".split(" "));
const IRREG = { built: "build", won: "win", led: "lead", taught: "teach", wrote: "write", made: "make", ran: "run", got: "get", went: "go", did: "do", done: "do", knew: "know", known: "know", found: "find", gave: "give", took: "take", began: "begin", held: "hold", spent: "spend", sold: "sell", bought: "buy", met: "meet", paid: "pay", said: "say", told: "tell", thought: "think", brought: "bring", kept: "keep", left: "leave", lost: "lose", felt: "feel", understood: "understand", grew: "grow", drew: "draw", chose: "choose", rose: "rise", fell: "fall", studied: "study" };
function stem(w) {
  if (IRREG[w]) return IRREG[w];
  if (w.length <= 3) return w;
  for (const [suf, rep] of [["ships", ""], ["ship", ""], ["ations", "ate"], ["ation", "ate"], ["ings", ""], ["ing", ""], ["ied", "y"], ["ies", "y"], ["ed", ""], ["ly", ""], ["es", ""], ["s", ""]])
    if (w.endsWith(suf) && w.length - suf.length >= 3) { w = w.slice(0, w.length - suf.length) + rep; break; }
  return w.length > 4 && w.endsWith("e") ? w.slice(0, -1) : w;
}
const SYN = { current: ["present", "now"], now: ["present", "current"], present: ["current"], job: ["experience", "work", "role"], work: ["experience", "role"], company: ["experience", "employer"], employer: ["experience", "company"], university: ["institute", "college", "education"], college: ["institute", "university", "education"], study: ["education", "institute", "university"], degree: ["bachelor", "master", "education"], graduat: ["education", "institute", "university"], skill: ["technical", "language"], intern: ["internship"], email: ["gmail", "mail"], phone: ["mobile", "contact"], award: ["achievement", "hackathon", "place"], win: ["place", "winner", "award"] };
const toks = s => (s.toLowerCase().match(/[a-z0-9+#]+/g) || []).filter(t => !STOP.has(t)).map(stem);

function buildBM25(texts) {
  const docs = texts.map(toks), df = new Map();
  docs.forEach(d => new Set(d).forEach(t => df.set(t, (df.get(t) || 0) + 1)));
  const avg = docs.reduce((a, d) => a + d.length, 0) / Math.max(1, docs.length);
  return { docs, df, avg, n: docs.length };
}
function bm25(index, query) {
  const base = toks(query), q = new Map();
  base.forEach(t => q.set(t, 1));
  base.forEach(t => (SYN[t] || []).forEach(s => { const st = stem(s); if (!q.has(st)) q.set(st, 0.5); }));
  return index.docs.map(d => {
    const tf = new Map(); d.forEach(t => tf.set(t, (tf.get(t) || 0) + 1));
    let s = 0;
    for (const [t, w] of q) {
      const f = tf.get(t); if (!f) continue;
      const idf = Math.log(1 + (index.n - index.df.get(t) + 0.5) / (index.df.get(t) + 0.5));
      s += w * idf * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * d.length / index.avg));
    }
    return s;
  });
}

const dot = (a, b) => { let s = 0; for (let k = 0; k < a.length; k++) s += a[k] * b[k]; return s; };

// Rank passages by a blend of meaning (embedding cosine) and exact words (BM25).
function rank(doc, qv, question) {
  const cos = doc.vecs.map(v => dot(v, qv));
  const kw = bm25(doc.bm25, question);
  const cmax = Math.max(...cos, 1e-6), kmax = Math.max(...kw, 1e-6);
  return cos.map((c, i) => ({ i, cos: c, kw: kw[i], score: 0.6 * (c / cmax) + 0.4 * (kw[i] / kmax) }))
    .sort((a, b) => b.score - a.score);
}

// Map the reader's normalised answer ("gmail. com") back onto the original characters.
function locate(ctx, ans) {
  const keep = /[\p{L}\p{N}]/u;
  const target = Array.from(ans.toLowerCase()).filter(c => keep.test(c)).join("");
  if (!target) return null;
  let flat = ""; const pos = [];
  for (let i = 0; i < ctx.length; i++) { const c = ctx.charAt(i); if (keep.test(c)) { flat += c.toLowerCase(); pos.push(i); } }
  const at = flat.indexOf(target);
  if (at < 0) return null;
  let end = pos[at + target.length - 1] + 1;
  if (/^[%+]/.test(ctx.slice(end))) end++;                        // keep "25%" and "120+"
  return [pos[at], end];
}

// The sentence (or line) around a span, for quoting back as evidence.
function evidence(ctx, span) {
  const startLine = ctx.lastIndexOf("\n", span[0] - 1) + 1;
  let endLine = ctx.indexOf("\n", span[1]); if (endLine < 0) endLine = ctx.length;
  // extend wrapped lines until a sentence end
  while (endLine < ctx.length && !/[.!?]$/.test(ctx.slice(startLine, endLine).trim())) {
    const next = ctx.indexOf("\n", endLine + 1);
    const nextLine = ctx.slice(endLine + 1, next < 0 ? ctx.length : next).trim();
    if (!nextLine || isBullet(nextLine) || isHeading(nextLine) || /^[A-Z]/.test(nextLine) && /[^,]$/.test(ctx.slice(startLine, endLine).trim()) && ctx.slice(startLine, endLine).trim().length < 70) break;
    endLine = next < 0 ? ctx.length : next;
  }
  let s = startLine, e = endLine;
  const text = ctx.slice(s, e);
  if (text.length > 320) {                                          // trim to the sentence that holds the span
    const rel0 = span[0] - s, rel1 = span[1] - s;
    const a = Math.max(text.lastIndexOf(". ", rel0) + 2, 0), b = text.indexOf(". ", rel1);
    s = s + (a > 1 ? a : 0); e = b > 0 ? startLine + b + 1 : e;
  }
  return { start: s, end: e };
}

// ---- answer phrasing: turn "Where did he do his internship?" + span into a full sentence ----
const PAST = { do: "did", build: "built", win: "won", lead: "led", teach: "taught", write: "wrote", make: "made", run: "ran", get: "got", go: "went", know: "knew", find: "found", give: "gave", take: "took", begin: "began", hold: "held", spend: "spent", sell: "sold", buy: "bought", meet: "met", pay: "paid", say: "said", tell: "told", think: "thought", bring: "brought", keep: "kept", leave: "left", lose: "lost", feel: "felt", understand: "understood", grow: "grew", draw: "drew", choose: "chose", rise: "rose", fall: "fell", have: "had", be: "was", come: "came", become: "became", see: "saw", send: "sent", set: "set", put: "put", cut: "cut", read: "read", let: "let", hit: "hit", split: "split", spin: "spun", stand: "stood", ship: "shipped", plan: "planned", stop: "stopped", scale: "scaled" };
const past = v => PAST[v] || (/e$/.test(v) ? v + "d" : /[^aeiou]y$/.test(v) ? v.slice(0, -1) + "ied" : v + "ed");
const third = v => ({ have: "has", do: "does", go: "goes", be: "is" })[v] || (/(s|sh|ch|x|z|o)$/.test(v) ? v + "es" : /[^aeiou]y$/.test(v) ? v.slice(0, -1) + "ies" : v + "s");
const PREP = /\b(at|in|on|for|from|to|of|with|by|about|into|under|as)$/i;
const ADV = /^(currently|still|now|usually|mainly|mostly|primarily|also|first|recently|previously|originally)$/i;
const SUBJ = "(he|she|they|it|you|we|I|the [\\w\\s'-]+?|this [\\w\\s'-]+?|[A-Z][\\w'-]+(?: [A-Z][\\w'-]+)?)";
const NOUN = "((?:(?!(?:did|does|do|is|are|was|were)\\b)[\\w'-]+ ?){1,4}?)";
const cap = s => s.charAt(0).toUpperCase() + s.slice(1);
const subjCase = s => /^(he|she|they|it|you|we|i)$/i.test(s) ? (s.toLowerCase() === "i" ? "I" : s.toLowerCase()) : s.replace(/^(The|This) /, m => m.toLowerCase());
const plural = s => /^(they|you|we|i)$/i.test(s);

// "currently work at" -> ["currently", "work", "at"]
function splitVerb(rest) {
  const w = rest.split(/\s+/); const adv = [];
  while (w.length > 1 && ADV.test(w[0])) adv.push(w.shift());
  return { adv: adv.join(" "), verb: w.shift().toLowerCase(), tail: w.join(" ") };
}
function clause(S, aux, rest, A, wh) {
  const { adv, verb, tail } = splitVerb(rest);
  const V = aux === "did" ? past(verb) : plural(S) || aux === "do" ? verb : third(verb);
  const subj = subjCase(S);
  const head = [subj, adv, V].filter(Boolean).join(" ");
  if (wh === "where") return `${head}${tail ? " " + tail : ""}${PREP.test(tail) ? "" : " at"} ${A}`;
  if (wh === "when") return `${head}${tail ? " " + tail : ""} in ${A}`;
  if (!tail) return `${head} ${A}`;
  if (PREP.test(tail)) return `${head} ${tail} ${A}`;
  return `${head} ${A} ${tail}`;
}
function phrase(question, answer) {
  const A = answer.trim().replace(/[\s.,;:]+$/, "");
  let q = question.trim().replace(/\s*\?+$/, "").replace(/\s+/g, " ");
  q = q.replace(/^\w+/, w => w.toLowerCase());
  let m;
  const out = s => cap(s.replace(/\s+/g, " ").trim()) + ".";
  const doQ = q.match(new RegExp(`^what (did|does|do) ${SUBJ} do(?: (.+))?$`));
  if (doQ) {                                                       // "What did he do at X?" -> "At X, he deployed ..."
    if (doQ[1] !== "did" || !/^\w+(ed|built|won|led|made|ran|wrote|taught)\b/i.test(A)) return null;
    const lead = doQ[3] ? cap(doQ[3]) + ", " + subjCase(doQ[2]) : cap(subjCase(doQ[2]));
    return out(`${lead} ${A.charAt(0).toLowerCase() + A.slice(1)}`);
  }
  if ((m = q.match(new RegExp(`^(where|when) (did|does|do) ${SUBJ} (.+)$`)))) return out(clause(m[3], m[2], m[4], A, m[1]));
  if ((m = q.match(new RegExp(`^where (is|are|was|were) ${SUBJ} (.+)$`)))) return out(`${subjCase(m[2])} ${m[1]} ${m[3]}${PREP.test(m[3]) ? "" : " in"} ${A}`);
  if ((m = q.match(new RegExp(`^(?:by )?how much (did|does|do) ${SUBJ} (.+)$`)))) { const c = clause(m[2], m[1], m[3], "", "what").trim(); return out(`${c} by ${A}`); }
  if ((m = q.match(new RegExp(`^how many ${NOUN} (did|does|do) ${SUBJ} (.+)$`)))) {
    const n = m[1], amount = new RegExp(n.split(" ").pop().replace(/s$/, ""), "i").test(A) ? A : `${A} ${n}`;
    return out(clause(m[3], m[2].toLowerCase(), m[4], amount, "what"));
  }
  if ((m = q.match(/^how many ([\w\s'-]+?) (are|were) there(.*)$/))) return out(`There ${m[2]} ${A} ${m[1]}${m[3]}`);
  if ((m = q.match(new RegExp(`^(what|which)(?: ${NOUN})? (did|does|do) ${SUBJ} (.+)$`)))) return out(clause(m[4], m[3], m[5], A, "what"));
  if ((m = q.match(/^(what|who|which) (is|are|was|were) (.+)$/))) {
    const np = m[3], be = m[2];
    const pro = np.match(/^(he|she|they|it|I|you|we) (.+)$/);
    if (pro) return out(`${subjCase(pro[1])} ${be} ${pro[2]} ${A}`);
    const part = np.match(/^(.+?) (\w+(?:-\w+)*(?:ed|en)|used|built|made|known|called|based|written|run|set) (.*)$/i);
    if (part && !/^(his|her|their|its|the|this|my|our)$/i.test(part[1].split(" ").pop())) return out(`${part[1]} ${be} ${part[2]} ${part[3]} ${A}`.replace(/\s+$/, ""));
    if (PREP.test(np)) return out(`${np.replace(PREP, "").trim()} ${be} ${np.match(PREP)[0]} ${A}`);
    return out(`${np} ${be} ${A}`);
  }
  if ((m = q.match(/^(which|what) ([\w\s'-]+?) (is|are|was|were) (.+)$/))) return out(`${A} ${m[3]} the ${m[2]} ${m[4]}`);
  if ((m = q.match(/^who (\w+) (.+)$/))) return out(`${A} ${m[1]} ${m[2]}`);
  if ((m = q.match(/^(which|what) ([\w\s'-]+?) (\w+s) (.+)$/))) return out(`The ${m[2]} that ${m[3]} ${m[4]} is ${A}`);
  return null;                                                     // caller shows the plain answer
}


// ---- what kind of message is this? ----
function intent(q) {
  const s = q.trim().toLowerCase().replace(/[?!.\s]+$/, "");
  const n = s.split(/\s+/).length;
  if (/^(hi+|hello|hey|yo|namaste|hola|good (morning|afternoon|evening))\b/.test(s) && n <= 4) return { type: "greet" };
  if (/^(thanks|thank you|thx|ty|ok|okay|cool|great|nice|awesome|perfect)\b/.test(s) && n <= 4) return { type: "thanks" };
  if (/(what('s| is) (this|the) (document|doc|pdf|file|resume|cv|paper) about|^summari[sz]e|^(give me )?(a )?summary|^overview|what does (this|the) (document|doc|pdf|file) (cover|contain))/.test(s)) return { type: "overview" };
  const t = s.match(/^(?:can you |please )?(?:tell me (?:more )?about|describe|explain|what about|talk about|give me (?:details|more) (?:on|about)|details (?:on|about)|list|show me)\s+(.+)$/);
  if (t) return { type: "about", topic: t[1] };
  if (/^(is|are|was|were|does|do|did|can|could|has|have|had|will|would|should)\b/.test(s)) return { type: "yesno" };
  return { type: "qa" };
}

// Sections whose heading shares a word with the topic ("his projects" -> PROJECTS).
function sectionsFor(doc, topic) {
  const want = new Set(toks(topic));
  const names = [...new Set(doc.passages.map(p => p.section).filter(Boolean))];
  return names.filter(n => toks(n).some(t => want.has(t)));
}

// Yes/no: check whether the specific things the question names appear in the document.
const GENERIC = new Set(["know", "use", "work", "have", "base", "mention", "include", "contain", "do", "make", "get", "experience", "familiar", "good", "skill", "able", "ever", "any", "candidate", "person", "document", "pdf", "resume", "cv"].map(stem));
function yesNo(doc, question) {
  const words = question.replace(/[?!.]+$/, "").split(/\s+/).slice(1);
  let keys = words.filter(w => /^[A-Z0-9]/.test(w) && !/^I$/.test(w)).map(w => w.replace(/[^\w+#.-]/g, "").replace(/\.$/, "")).filter(Boolean);
  if (!keys.length) keys = words.filter(w => { const t = toks(w)[0]; return t && !GENERIC.has(t); });
  const keyToks = keys.map(k => ({ word: k, tok: toks(k)[0] })).filter(k => k.tok);
  if (!keyToks.length) return null;
  const missing = keyToks.filter(k => !doc.vocab.has(k.tok));
  if (missing.length) return { found: false, missing: missing.map(k => k.word) };
  // quote the line that names the most key words (rarest first on ties)
  const df = t => doc.bm25.df.get(t) || 0;
  let best = null;
  doc.passages.forEach((p, i) => {
    let off = 0;
    for (const line of p.text.split("\n")) {
      if (line !== p.section) {
        const lt = new Set(toks(line));
        const hits = keyToks.filter(k => lt.has(k.tok));
        const score = hits.length * 100 - Math.min(...hits.map(k => df(k.tok)), 99);
        if (hits.length && (!best || score > best.score)) {
          const w = hits.slice().sort((a, b) => df(a.tok) - df(b.tok))[0].word;
          const at = line.toLowerCase().indexOf(w.toLowerCase());
          best = { score, found: true, i, start: off, end: off + line.length, line, span: at >= 0 ? [off + at, off + at + w.length] : null };
        }
      }
      off += line.length + 1;
    }
  });
  return best || { found: true, i: 0, start: 0, end: 0, line: "", span: null };
}

function indexDoc(passages, vecs) {
  const texts = passages.map(p => p.text);
  const bm = buildBM25(texts);
  const vocab = new Set(); bm.docs.forEach(d => d.forEach(t => vocab.add(t)));
  return { passages, vecs, bm25: bm, vocab, sections: [...new Set(passages.map(p => p.section).filter(Boolean))] };
}

// ---- the full question -> answer step ----
async function answerQuestion(doc, question, { embed, qa, topK = 4 }) {
  const [qv] = await embed([question]);
  const ranked = rank(doc, qv, question);
  const top = ranked.slice(0, topK);
  const cands = [];
  for (const r of top) {
    const ctx = doc.passages[r.i].text;
    const out = await qa(question, ctx);
    const span = out && out.answer ? locate(ctx, out.answer) : null;
    cands.push({ ...r, ctx, raw: out ? out.answer : "", reader: out ? out.score : 0, span,
      answer: span ? ctx.slice(span[0], span[1]) : (out ? out.answer.trim() : "") });
  }
  // The reader's confidence decides; retrieval rank breaks near-ties.
  const rmax = top[0] ? top[0].score : 1;
  cands.forEach(c => { c.final = c.reader * (0.75 + 0.25 * c.score / rmax); });
  const best = cands.filter(c => c.answer).sort((a, b) => b.final - a.final)[0] || null;
  return { best, cands, ranked };
}

if (typeof window !== "undefined") Object.assign(window, { AP: { structure, buildBM25, rank, locate, evidence, phrase, answerQuestion, isHeading, intent, sectionsFor, yesNo, indexDoc, toks } });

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
// If the words occur more than once, prefer whole-word matches near the question's words.
function locate(ctx, ans, question = "") {
  const keep = /[\p{L}\p{N}]/u;
  const target = Array.from(ans.toLowerCase()).filter(c => keep.test(c)).join("");
  if (!target) return null;
  let flat = ""; const pos = [];
  for (let i = 0; i < ctx.length; i++) { const c = ctx.charAt(i); if (keep.test(c)) { flat += c.toLowerCase(); pos.push(i); } }
  const qt = new Set(toks(question));
  let best = null;
  for (let at = flat.indexOf(target); at >= 0; at = flat.indexOf(target, at + 1)) {
    let start = pos[at], end = pos[at + target.length - 1] + 1;
    if (/^[%+]/.test(ctx.slice(end))) end++;                      // keep "25%" and "120+"
    if (ctx.charAt(start - 1) === "+" && /\d/.test(ctx.charAt(start))) start--;
    const whole = !keep.test(ctx.charAt(start - 1) || " ") && !keep.test(ctx.charAt(end) || " ");
    const near = toks(ctx.slice(Math.max(0, start - 90), end + 90)).filter(t => qt.has(t)).length;
    const score = (whole ? 100 : 0) + near;
    if (!best || score > best.score) best = { score, span: [start, end] };
  }
  return best ? best.span : null;
}

// The sentence (or line) around a span, for quoting back as evidence.
function evidence(ctx, span) {
  let startLine = ctx.lastIndexOf("\n", span[0] - 1) + 1;
  // a wrapped line that starts mid-sentence: back up to where the sentence begins
  const inLine = ctx.slice(startLine, span[0]).lastIndexOf(". ");
  if (inLine >= 0) startLine += inLine + 2;
  else for (let guard = 0; guard < 3 && startLine > 0 && /^[a-z(]/.test(ctx.slice(startLine)); guard++) {
    const prev = ctx.lastIndexOf("\n", startLine - 2) + 1, prevText = ctx.slice(prev, startLine - 1);
    const dot = prevText.lastIndexOf(". ");
    if (dot >= 0) { startLine = prev + dot + 2; break; }
    if (isHeading(prevText)) break;
    startLine = prev;
  }
  let endLine = ctx.indexOf("\n", span[1]); if (endLine < 0) endLine = ctx.length;
  // extend wrapped lines until a sentence end
  while (endLine < ctx.length && !/[.!?]$/.test(ctx.slice(startLine, endLine).trim())) {
    const next = ctx.indexOf("\n", endLine + 1);
    const nextLine = ctx.slice(endLine + 1, next < 0 ? ctx.length : next).trim();
    if (!nextLine || isBullet(nextLine) || isHeading(nextLine) || /^[A-Z]/.test(nextLine) && /[^,]$/.test(ctx.slice(startLine, endLine).trim()) && ctx.slice(ctx.lastIndexOf("\n", endLine - 1) + 1, endLine).trim().length < 70) break;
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
const ADV = /^(currently|still|now|usually|mainly|mostly|primarily|also|first|recently|previously|originally|actually|ever)$/i;
const PRON = /^(he|she|they|it|you|we|I)$/;
const VERBS = new Set(("do work build make reach use join get win graduate study deploy mentor handle cut integrate know serve return retrieve support lead teach develop " +
  "design create achieve receive earn publish write start finish complete live grow reduce improve increase run train score attend intern have say mean need require cost " +
  "take give go come contain include produce process store split embed read answer extract solve show provide offer hold own manage spend ship launch found buy sell pay see " +
  "find call help play learn major specialize focus belong happen begin end last rank compute output send accept reject load choose pick prefer report mention list describe " +
  "cover rely depend lose beat finish organize organise automate optimize optimise engineer architect contribute collaborate maintain test fix migrate scale lower raise save cover").split(" "));
const cap = s => s.charAt(0).toUpperCase() + s.slice(1);
const subjCase = s => PRON.test(s) || /^(he|she|they|it|you|we|i)$/i.test(s) ? (s.toLowerCase() === "i" ? "I" : s.toLowerCase()) : s.replace(/^(The|This|A|An) /, m => m.toLowerCase());
const plural = s => /^(they|you|we|i)$/i.test(s);
const PARTICIPLE = /^(\w+(?:-\w+)*(?:ed|en)|used|built|made|known|called|based|written|run|set|done|held|found|taught|led|won|kept|sent|spent|paid|split|put|cut|read)$/i;

// "the low-light model reach" -> subject "the low-light model", rest "reach"
function splitSubj(body) {
  const w = body.split(/\s+/);
  if (PRON.test(w[0]) || /^(he|she|they|it|you|we)$/i.test(w[0])) return { S: w[0], rest: w.slice(1).join(" ") };
  let k = w[0].match(/^(the|this|a|an|their|his|her|its|our|my)$/i) ? 2 : 1;
  for (let j = k; j < w.length; j++) {
    let v = j; while (v < w.length - 1 && ADV.test(w[v])) v++;
    if (/^[A-Z0-9]/.test(w[v])) continue;
    if (VERBS.has(w[v].toLowerCase()) || v === w.length - 1) return { S: w.slice(0, j).join(" "), rest: w.slice(j).join(" ") };
  }
  return { S: w.slice(0, k).join(" "), rest: w.slice(k).join(" ") };
}
// "currently work at" -> adverb "currently", verb "work", tail "at"
function splitVerb(rest) {
  const w = rest.split(/\s+/); const adv = [];
  while (w.length > 1 && ADV.test(w[0])) adv.push(w.shift());
  return { adv: adv.join(" "), verb: (w.shift() || "").toLowerCase(), tail: w.join(" ") };
}
function clause(body, aux, A, wh) {
  const { S, rest } = splitSubj(body);
  const { adv, verb, tail } = splitVerb(rest);
  if (!verb) return null;
  const V = aux === "did" ? past(verb) : plural(S) || aux === "do" ? verb : third(verb);
  const head = [subjCase(S), adv, V].filter(Boolean).join(" ");
  if (wh === "where") return `${head}${tail ? " " + tail : ""}${PREP.test(tail) ? "" : " at"} ${A}`;
  if (wh === "when") return `${head}${tail ? " " + tail : ""} in ${A}`;
  if (!tail) return `${head} ${A}`;
  if (PREP.test(tail)) return `${head} ${tail} ${A}`;
  return `${head} ${A} ${tail}`;
}
// Multi-word ALL-CAPS answers (a name in a header) read better in title case.
const niceAnswer = a => /^[A-Z][A-Z.'-]+(\s+[A-Z][A-Z.'-]+)+$/.test(a) ? a.toLowerCase().replace(/\b\w/g, c => c.toUpperCase()) : a;

function phrase(question, answer) {
  const A = niceAnswer(answer.trim().replace(/[\s.,;:]+$/, ""));
  let q = question.trim().replace(/\s*\?+$/, "").replace(/\s+/g, " ");
  q = q.replace(/^\w+/, w => w.toLowerCase()).replace(/^(can you tell me|tell me|do you know|please tell me) /, "");
  let m, c;
  const out = s => s ? cap(s.replace(/\s+/g, " ").trim()) + "." : null;
  if ((m = q.match(/^what (did|does|do) (.+?) do(?: (at|in|for|with|during|on) (.+))?$/))) {   // "What did he do at X?"
    if (m[1] !== "did" || !/^\w+(ed|built|won|led|made|ran|wrote|taught)\b/i.test(A)) return null;
    const lead = m[4] ? cap(m[3] + " " + m[4]) + ", " + subjCase(m[2]) : cap(subjCase(m[2]));
    return out(`${lead} ${A.charAt(0).toLowerCase() + A.slice(1)}`);
  }
  if ((m = q.match(/^what (can't|cannot|can|could|should|must|will|won't|would) (.+?) do(.*)$/))) return out(`${subjCase(m[2])} ${m[1]} ${A}${m[3]}`);
  if ((m = q.match(/^(where|when) (did|does|do) (.+)$/))) return out(clause(m[3], m[2], A, m[1]));
  if ((m = q.match(/^when (is|are|was|were) (.+) (\S+)$/)) && PARTICIPLE.test(m[3])) return out(`${m[2]} ${m[1]} ${m[3]} in ${A}`);
  if ((m = q.match(/^where (is|are|was|were) (.+)$/))) { const { S, rest } = splitSubj(m[2]); return out(`${subjCase(S)} ${m[1]} ${rest}${PREP.test(rest) ? "" : " in"} ${A}`); }
  if ((m = q.match(/^(?:by )?how much (did|does|do) (.+)$/))) { c = clause(m[2], m[1], "", "what"); return c && out(`${c.trim()} by ${A}`); }
  if ((m = q.match(/^how many ((?:(?!(?:did|does|do|is|are|was|were)\b)[\w'-]+ ?){1,4}?) (did|does|do) (.+)$/))) {
    const n = m[1].trim(), amount = new RegExp(n.split(" ").pop().replace(/s$/, ""), "i").test(A) ? A : `${A} ${n}`;
    return out(clause(m[3], m[2], amount, "what"));
  }
  if ((m = q.match(/^how many ([\w\s'-]+?) (are|were) there(.*)$/))) return out(`There ${m[2]} ${A} ${m[1]}${m[3]}`);
  if ((m = q.match(/^how many ([\w\s'-]+?) (are|is|were|was) (\S+)(.*)$/)) && PARTICIPLE.test(m[3])) {
    const amount = new RegExp(m[1].split(" ").pop().replace(/s$/, ""), "i").test(A) ? A : `${A} ${m[1]}`;
    return out(`${amount} ${m[2]} ${m[3]}${m[4]}`);
  }
  if ((m = q.match(/^how (is|are|was|were) (.+?) (\S+)((?: .+)?)$/)) && PARTICIPLE.test(m[3])) {
    const prep = /^(by|with|using|through|via|in|from|on|at)\b/i.test(A) ? "" : " with";
    return out(`${m[2]} ${m[1]} ${m[3]}${m[4]}${prep} ${A}`);
  }
  if ((m = q.match(/^what happens (?:to|with) (.+)$/))) {
    if (!/^\w+(ed|en)\b/i.test(A)) return null;
    return out(`${m[1]} ${/s$/.test(m[1].split(" ").pop()) ? "are" : "is"} ${A}`);
  }
  if ((m = q.match(/^(what|which)(?: ((?:(?!(?:did|does|do|is|are|was|were)\b)[\w'-]+ ?){1,4}?))? (did|does|do) (.+)$/))) return out(clause(m[4], m[3], A, "what"));
  if ((m = q.match(/^(what|who|which) (is|are|was|were) (.+)$/))) {
    const np = m[3], be = m[2];
    const pro = np.match(/^(he|she|they|it|I|you|we) (.+)$/);
    if (pro) return out(`${subjCase(pro[1])} ${be} ${pro[2]} ${A}`);
    const w = np.split(" ");
    const j = w.findIndex((x, k) => k >= 1 && PARTICIPLE.test(x) && !/^(his|her|their|its|the|this|my|our|a|an)$/i.test(w[k - 1]));
    if (j > 0) return out(`${w.slice(0, j).join(" ")} ${be} ${w.slice(j).join(" ")} ${A}`);
    if (PREP.test(np)) return out(`${np.replace(PREP, "").trim()} ${be} ${np.match(PREP)[0]} ${A}`);
    return out(`${np} ${be} ${A}`);
  }
  if ((m = q.match(/^(which|what) ([\w\s'-]+?) (is|are|was|were) (.+)$/))) {
    const pro = m[4].match(/^(he|she|they|it|I|you|we) (.+)$/);
    if (pro) return out(`${subjCase(pro[1])} ${m[3]} ${pro[2]} ${A}`);
    const first = m[4].split(" ")[0];
    if (PARTICIPLE.test(first)) return out(`the ${m[2]} ${m[4]} ${m[3]} ${A}`);
    return out(`${A} ${m[3]} the ${m[2]} ${m[4]}`);
  }
  if ((m = q.match(/^who (\w+) (.+)$/))) return out(`${A} ${m[1]} ${m[2]}`);
  if ((m = q.match(/^(which|what) ([\w\s'-]+?) (\w+s) (.+)$/))) return out(`the ${m[2]} that ${m[3]} ${m[4]} is ${A}`);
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
  const d = q.trim().replace(/[?!.\s]+$/, "").match(/^what (?:did|does|do) (\w+) (?:do|work on) (?:at|in|for|with|during|on) (.+)$/i);
  if (d) return { type: "about", topic: d[2], who: d[1] };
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
// Does the answer have the right shape for the question? (an employer is not a university, a "when" needs a date)
const ORG_Q = /\b(company|companies|employer|firm|organi[sz]ation|startup)\b|\bwork(s|ing|ed)? (at|for)\b|^where (does|did|do) .*\bwork\b/i;
const EDU_Q = /\b(university|college|institute|school|stud(y|ied)|graduat\w*|degree|alma mater)\b/i;
const EDU_A = /\b(university|college|institute|school|iit|nit|iiit|bits|academy)\b/i;
const NUM_Q = /^(how (many|much|long|old)|by how much)\b|\b(rating|rank|score|cpi|gpa|percentage|count|salary|price|cost|age)\b/i;
const DATE_Q = /^when\b|\b(what|which) (year|date|month)\b/i;
const NUMWORD = /\d|\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|hundred|thousand|million|billion|dozen)\b/i;
const DATEISH = /\b(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\b|\b\d{4}\b|\d{1,2}[/-]\d{1,2}|\b(today|yesterday|present)\b/i;
const CURRENT_Q = /\b(current(ly)?|now|presently|at present|these days|today)\b|\b(does|do|is|are) \w+ (work|working|employed)\b/i;
const CURRENT_P = /\b(present|current|now|ongoing|till date|to date)\b/i;
// "Databases & Cloud | PostgreSQL, ..." or "CPI: 9.04": the label of the line the answer sits on.
function lineLabel(ctx, span) {
  const ls = ctx.lastIndexOf("\n", span[0] - 1) + 1, le = ctx.indexOf("\n", span[1]);
  const line = ctx.slice(ls, le < 0 ? ctx.length : le), rel = span[0] - ls;
  const segs = line.split(" | "); let off = 0, k = 0;
  for (; k < segs.length; k++) { if (rel < off + segs[k].length + 3) break; off += segs[k].length + 3; }
  const seg = segs[Math.min(k, segs.length - 1)] || "";
  const m = seg.replace(/^[•●▪◦‣∙·*–-]\s*/, "").match(/^([^:]{1,40}):\s/);
  if (m) return rel > off + seg.indexOf(":") ? m[1] : "";
  return k > 0 ? segs[0] : "";
}
const WHERE_Q = /^where\b/i;
const ROLE_A = /\b(engineer|developer|intern|manager|analyst|designer|scientist|consultant|associate|director|lead|architect|officer|assistant)\b/i;
const PAST_RANGE = /\b(?:19|20)\d{2}\s*[–—-]\s*(?:[A-Za-z]{3,9}\.?\s*)?(?:19|20)\d{2}\b/;
// The thing being asked for: "Which programming languages does..." -> "languages"; "What is his CPI" -> "CPI".
function headNoun(q) {
  const s = q.trim().replace(/[?!.]+$/, "");
  const m = s.match(/^(?:which|what|how many)\s+([\w\s'-]+?)\s+(?:does|did|do|is|are|was|were|has|have|can)\b/i)
    || s.match(/^(?:what|which) (?:is|are|was|were) (?:his|her|their|its|the|my|our|your)\s+([\w\s'-]+?)(?:\s+(?:at|in|on|for|of|with)\b.*)?$/i);
  return m ? toks(m[1]).pop() || null : null;
}
function typeFit(q, a, ctx, span, anchorToks = []) {
  let f = 1;
  if (ctx && span) {
    const label = lineLabel(ctx, span);
    const skip = new Set(anchorToks), head = headNoun(q);
    const qt = new Set(toks(q).filter(t => !GENERIC.has(t) && !skip.has(t)));
    const lt = toks(label);
    if (label && label.length <= 40 && !/\n/.test(a) && (head ? lt.includes(head) : lt.some(t => qt.has(t)))) f *= 20;
    if (CURRENT_Q.test(q)) f *= CURRENT_P.test(ctx) ? 2.5 : PAST_RANGE.test(ctx) ? 0.4 : 1;
  }
  if (WHERE_Q.test(q) && ROLE_A.test(a)) f *= 0.2;
  if (/\n/.test(a) && ctx && span) {                               // a span across a short "field" line glues two fields together;
    const ls = ctx.lastIndexOf("\n", span[0] - 1) + 1, le = ctx.indexOf("\n", span[0]);  // across wrapped prose it is fine
    const line = ctx.slice(ls, le < 0 ? ctx.length : le);
    if (line.length < 60 || line.includes(" | ")) f *= 0.5;
  }
  if (ORG_Q.test(q) && !EDU_Q.test(q) && EDU_A.test(a)) f *= 0.25;
  if (EDU_Q.test(q) && EDU_A.test(a)) f *= 1.3;
  if (NUM_Q.test(q) && !NUMWORD.test(a)) f *= 0.3;
  if (DATE_Q.test(q) && !DATEISH.test(a)) f *= 0.3;
  return f;
}
// Names the question spells out ("Codeforces", "Standard Chartered") must appear in the passage that answers it.
function anchors(doc, question) {
  const words = question.replace(/[?!.]+$/, "").split(/\s+/).slice(1);
  const t = words.filter(w => /^[A-Z0-9]/.test(w) && w !== "I").flatMap(w => toks(w)).filter(x => doc.vocab.has(x));
  return [...new Set(t)];
}

// The reader handles "which company ... currently work at" far better than "where does ... work".
function readerQuestion(q) {
  const m = q.trim().replace(/\?+$/, "").match(/^where (does|do|is|are|did) (.+?) (currently |now )?(work|working|employed|intern|interned)\b(.*)$/i);
  if (!m) return q;
  const past = /^did$/i.test(m[1]) || /intern/i.test(m[4]);
  return past ? `Which company did ${m[2]} ${/intern/i.test(m[4]) ? "intern" : "work"} at${m[5]}?` : `Which company ${/^(do|are)$/i.test(m[1]) ? "do" : "does"} ${m[2]} currently work at${m[5]}?`;
}

async function answerQuestion(doc, question, { embed, qa, topK = 4 }) {
  const rq = readerQuestion(question);
  const [qv] = await embed([question]);
  const ranked = rank(doc, qv, question);
  const anc = anchors(doc, question);
  const hasAll = i => anc.every(t => doc.bm25.docs[i].includes(t));
  const anchored = anc.length ? ranked.filter(r => hasAll(r.i)) : [];
  // read the best-ranked passages, making sure the ones that name the question's anchors are among them
  let top = ranked.slice(0, topK);
  for (const r of anchored.slice(0, 2)) if (!top.includes(r)) top = [...top.slice(0, topK - 1), r];
  top = [...new Set(top)].sort((a, b) => b.score - a.score);
  const rmax = ranked[0] ? ranked[0].score : 1;
  const cands = [];
  for (const r of top) {
    const ctx = doc.passages[r.i].text;
    let outs = await qa(rq, ctx);                                  // the reader's top few spans for this passage
    outs = (Array.isArray(outs) ? outs : [outs]).filter(o => o && o.answer);
    const anchorFit = anchored.length ? (hasAll(r.i) ? 1 : 0.2) : 1;
    let pick = null;
    for (const o of outs) {
      const span = locate(ctx, o.answer, rq);
      if (span) {                                                  // close an unbalanced "(max 1525" -> "(max 1525)"
        const a = ctx.slice(span[0], span[1]), close = ctx.slice(span[1], span[1] + 24).search(/[)\n]/);
        if ((a.match(/\(/g) || []).length > (a.match(/\)/g) || []).length && close >= 0 && ctx.charAt(span[1] + close) === ")") span[1] += close + 1;
      }
      const answer = span ? ctx.slice(span[0], span[1]) : o.answer.trim();
      const fit = typeFit(rq, answer, ctx, span, anc);
      const final = o.score * fit * anchorFit * (0.75 + 0.25 * r.score / rmax);
      if (!pick || final > pick.final) pick = { raw: o.answer, reader: o.score, span, answer, fit, final };
    }
    cands.push({ ...r, ctx, anchorFit, ...(pick || { raw: "", reader: 0, span: null, answer: "", fit: 0, final: 0 }) });
  }
  const best = cands.filter(c => c.answer).sort((a, b) => b.final - a.final)[0] || null;
  // How much to trust it: the reader's own score, backed up by the search agreeing and by named anchors.
  let confidence = "none";
  if (best) {
    const supported = best.i === ranked[0].i && (anchored.length ? best.anchorFit === 1 : true);
    const strong = (supported && (anchored.length > 0 || best.fit > 1)) || best.fit >= 20;
    const r = best.reader;
    confidence = r >= 0.15 || (r >= 0.03 && strong) ? "high" : r >= 0.03 || strong || (supported && r >= 0.01) ? "medium" : r >= (anchored.length && best.anchorFit === 1 ? 0.0005 : 0.005) ? "low" : "none";
  }
  return { best, cands, ranked, anchors: anc, confidence };
}

if (typeof window !== "undefined") Object.assign(window, { AP: { structure, buildBM25, rank, locate, evidence, phrase, answerQuestion, isHeading, intent, sectionsFor, yesNo, indexDoc, toks, typeFit, anchors, readerQuestion } });

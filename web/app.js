"use strict";
const $ = (id) => document.getElementById(id);
/** Build an element. Text always goes in as text, never as HTML. */
function el(tag, props = {}, ...kids) {
  const { style, dataset, ...rest } = props;
  const n = Object.assign(document.createElement(tag), rest);
  if (style) Object.assign(n.style, style);
  n.append(...kids.flat().filter((k) => k !== null && k !== undefined && k !== ""));
  return n;
}
const safe = (u) => (/^https?:\/\//i.test(u) ? u : "#");
const out = (url, ...kids) => el("a", { href: safe(url), target: "_blank", rel: "noopener noreferrer" }, ...kids);
const date = (iso) => new Date(iso + "T12:00").toLocaleDateString("en-US", { year: "numeric", month: "short", day: "numeric" });

/** "2025", "2025-03" or "2025-03-07", said in words. Anything else is left alone. */
function when(d) {
  const [y, mo, day] = d.split("-");
  if (!/^\d{4}(-\d\d){0,2}$/.test(d)) return d;
  return day ? date(d) : mo ? new Date(+y, mo - 1, 15).toLocaleDateString("en-US", { year: "numeric", month: "short" }) : y;
}

async function api(path, options) {
  let r;
  try { r = await fetch(path, options); } catch { throw new Error("The app has stopped. Start it again in Terminal, then reload this page."); }
  const j = await r.json();
  if (j.error && !("done" in j)) throw new Error(j.error);
  return j;
}
/** Start slow work and wait for it, showing what it's doing. */
async function work(path, options) {
  const { job } = await api(path, options);
  for (;;) {
    const s = await api("/api/job?id=" + job);
    if (s.error) throw new Error(s.error);
    if (s.done) return s.result;
    $("wait-text").textContent = s.status + "…"; $("wait").hidden = false;
    await new Promise((r) => setTimeout(r, 350));
  }
}
function fail(e) { $("error").firstElementChild.textContent = e.message; $("error").hidden = false; }
$("error").lastElementChild.onclick = () => { $("error").hidden = true; };

let view = "all", song = null, latest = 0, picked = 0, yoursUrl = null, yoursId = null;

// ---- start screen
async function start() {
  latest++; picked++; song = null; stop();
  $("results").hidden = $("playing").hidden = $("wait").hidden = true; $("start").hidden = false;
  document.title = "Sound-alikes";
  try {
    const s = await api("/api/start");
    $("recent").hidden = !s.recent.length;
    $("recent").querySelector("ul").replaceChildren(...s.recent.map((r) => el("li", {}, el("button", { type: "button", onclick: () => { location.hash = r.id; } }, r.name))));
    $("notice").hidden = s.pool > 0;
    if (!s.pool) $("notice").replaceChildren("There are no artists to compare against yet. In Terminal, build a pool from a few you like, then restart the app: ",
      el("code", {}, 'python src/soundalike.py --seeds "Artist One, Artist Two"'));
  } catch (e) { fail(e); }
}
async function add(path, body, file) {
  const mine = ++latest; $("error").hidden = true;
  $("wait-text").textContent = "Reading the song…"; $("wait").hidden = false;
  try {
    const { song: id } = await work(path, { method: "POST", headers: { "X-Soundalike": "1" }, body });
    if (mine !== latest) return;
    if (yoursUrl) URL.revokeObjectURL(yoursUrl);
    yoursUrl = file ? URL.createObjectURL(file) : null; yoursId = id;
    if (location.hash === "#" + id) open(id); else location.hash = id;
  } catch (e) { if (mine === latest) { $("wait").hidden = true; fail(e); } }
}
const upload = (f) => f && add("/api/songs?name=" + encodeURIComponent(f.name), f, f);
$("file").onchange = (e) => { upload(e.target.files[0]); e.target.value = ""; };
$("find").onsubmit = (e) => { e.preventDefault(); const w = $("words").value.trim(); if (w) add("/api/songs?find=" + encodeURIComponent(w)); };
addEventListener("dragover", (e) => { e.preventDefault(); $("drop").classList.add("over"); });
addEventListener("dragleave", (e) => { if (!e.relatedTarget) $("drop").classList.remove("over"); });
addEventListener("drop", (e) => { e.preventDefault(); $("drop").classList.remove("over"); upload(e.dataTransfer.files[0]); });

// ---- playing: one song at a time
const audio = { yours: $("audio-yours"), theirs: $("audio-theirs") };
function stop() { for (const a of Object.values(audio)) a.pause(); }
function button(which, node, name) {
  const a = audio[which];
  a.onplay = () => { node.textContent = "Pause"; }; a.onpause = a.onended = () => { node.textContent = name; };
  node.textContent = name;
}
$("play-yours").onclick = () => {
  const a = audio.yours;
  if (!a.paused) return a.pause();
  audio.theirs.pause();
  a.play().catch(() => fail(new Error("This browser can't play that file.")));
};
audio.yours.onloadedmetadata = () => { audio.yours.currentTime = audio.yours.duration * 0.3 || 0; };

// ---- results
async function open(id) {
  song = id; setView("all"); $("start").hidden = true; $("results").hidden = $("playing").hidden = false;
  $("play-yours").hidden = !(yoursUrl && yoursId === id);
  if (!$("play-yours").hidden) { audio.yours.src = yoursUrl; button("yours", $("play-yours"), "Play"); }
  await list();
}
async function list() {
  const mine = ++latest; $("error").hidden = true; picked++; stop();
  $("results").classList.remove("show-detail");
  $("matches").replaceChildren(); $("detail").replaceChildren(); $("list-note").textContent = "";
  $("wait-text").textContent = "Comparing…"; $("wait").hidden = false;
  try {
    const q = new URLSearchParams(new FormData($("filters"))); q.set("song", song);
    const r = view === "kept" ? await api("/api/kept?song=" + encodeURIComponent(song)) : await work("/api/matches?" + q);
    if (mine !== latest) return;
    $("song-name").textContent = r.song.name; document.title = r.song.name + ", sound-alikes";
    tally(r.tally);
    $("list-note").textContent = view === "kept" ? (r.matches.length ? "Matches you marked as sounding right." : "Nothing kept yet. Open a match and choose “Sounds right”.")
      : !r.matches.length ? "Nobody fits those limits. Try a bigger audience or an earlier start."
      : r.weak ? "These are weak matches. A pool with more artists near this sound would help."
      : `Closest first, out of ${r.pool.toLocaleString()} songs. A perfect match scores 100.`;
    $("matches").replaceChildren(...r.matches.map((m) => {
      const b = el("button", { type: "button", onclick: () => { show(m, b); $("results").classList.add("show-detail"); if (matchMedia("(max-width: 52rem)").matches) scrollTo(0, 0); } },
        el("span", { className: "m-artist" }, m.artist), el("span", { className: "m-title" }, m.title),
        m.studied ? el("span", { className: "m-studied" }, "Rollout researched") : "",
        el("span", { className: "m-mark" }, MARKED[m.mark]),
        el("span", { className: "m-score" }, String(Math.round(m.similarity * 100))));
      return el("li", {}, b);
    }));
    if (r.matches.length) show(r.matches[0], $("matches").querySelector("button"));
  } catch (e) { if (mine === latest) fail(e); }
  if (mine === latest) $("wait").hidden = true;
}
$("filters").onchange = list; $("filters").onsubmit = (e) => e.preventDefault();

const MARKED = { yes: "Kept", no: "Doesn't fit", "": "" };
function tally(t) { $("view-kept").textContent = t.judged ? `Kept (${t.yes} of ${t.judged} judged)` : "Kept"; }
function setView(v) { view = v; $("filters").hidden = v === "kept"; $("view-all").setAttribute("aria-pressed", String(v === "all")); $("view-kept").setAttribute("aria-pressed", String(v === "kept")); }
$("view-all").onclick = () => { setView("all"); list(); }; $("view-kept").onclick = () => { setView("kept"); list(); };
const post = (path, body) => api(path, { method: "POST", headers: { "X-Soundalike": "1", "Content-Type": "application/json" }, body: JSON.stringify(body) });

/** "Does it fit?" Choosing the same answer twice clears it. */
function judge(m, b) {
  const box = el("div", { className: "judge", role: "group", ariaLabel: "Does it sound like your song?" });
  const draw = () => box.replaceChildren(...[["yes", "Sounds right"], ["no", "Doesn't fit"]].map(([v, name]) => {
    const n = el("button", { type: "button", onclick: async () => {
      const mark = m.mark === v ? "" : v;
      try { tally(await post("/api/mark", { song, row: m.row, mark, similarity: m.similarity })); } catch (e) { return fail(e); }
      m.mark = mark; b.querySelector(".m-mark").textContent = MARKED[mark]; draw(); box.children[v === "yes" ? 0 : 1].focus();
    } }, name);
    n.setAttribute("aria-pressed", String(m.mark === v)); return n;
  }));
  draw(); return box;
}

async function show(m, b) {
  const mine = ++picked; audio.theirs.pause(); audio.theirs.removeAttribute("src");
  for (const x of $("matches").querySelectorAll("button")) x.setAttribute("aria-current", String(x === b));
  const still = () => mine === picked;
  const cover = el("img", { className: "cover", alt: "" }); cover.removeAttribute("src");
  const play = el("button", { type: "button", className: "play" });
  button("theirs", play, "Play 30 seconds");
  play.onclick = async () => {
    const a = audio.theirs;
    if (!a.paused) return a.pause();
    audio.yours.pause();
    try {
      if (!a.src) { const { url } = await api("/api/preview?row=" + m.row); if (!still()) return; if (!url) throw new Error("Deezer has no preview for this song right now."); a.src = safe(url); }
      await a.play();
    } catch (e) { if (still() && e.name !== "AbortError") fail(e.name === "Error" ? e : new Error("The preview wouldn't play. Try the Deezer link.")); }
  };
  const facts = el("p", { className: "quiet" }, `${m.fans.toLocaleString()} Deezer fans, found through ${m.lane}`);
  const why = el("section", { className: "block" }, el("h3", {}, "Why it sounds similar"));
  const roll = el("section", { className: "block" }, el("h3", {}, "How it was rolled out"));
  const links = el("section", { className: "block" }, el("h3", {}, "Links"));
  $("detail").replaceChildren(
    el("button", { type: "button", className: "back", onclick: () => { $("results").classList.remove("show-detail"); audio.theirs.pause(); b.focus(); } }, "All matches"),
    el("div", { className: "head" }, cover, el("div", {}, el("h2", {}, m.artist), el("p", {}, m.title), play)), facts, judge(m, b), why, roll, links);
  const q = `song=${encodeURIComponent(song)}&row=${m.row}`;
  let w;
  try { w = await api("/api/why?" + q); } catch (e) { return still() && fail(e); }
  if (!still()) return;

  const heard = el("p", { className: "heard" });
  why.append(el("p", { className: "lead" }, w.summary), heard,
    el("div", { className: "key" }, el("span", {}, el("i", { className: "dot yours" }), "Your song"), el("span", {}, el("i", { className: "dot theirs" }), m.artist)),
    ...w.scales.map(scale), textures(w.textures), method());
  const said = el("div"); roll.append(said); rollout(said, m, b, w, still);
  const timeline = el("div", { className: "sub" }, el("p", { className: "quiet" }, "Getting release dates from Deezer…")); roll.append(timeline);
  const people = el("div", { className: "links" }, el("span", { className: "quiet" }, "Looking up the artist's profiles…"));
  links.append(el("h4", {}, "The song"), row(w.song_links), el("h4", {}, "The artist"), people,
    el("p", { className: "quiet" }, "Filled buttons go straight to the page. Outlined ones open a search."));

  api("/api/heard?" + q).then((h) => { if (h.tags.length) heard.textContent = `The music model hears ${words(h.tags)} in both.`; else heard.remove(); }).catch(() => heard.remove());
  api("/api/links?" + q).then((l) => people.replaceWith(row(l))).catch((e) => people.replaceChildren(e.message));
  api("/api/release?" + q).then((r) => {
    if (r.cover) cover.src = safe(r.cover);
    if (r.by) facts.after(el("p", { className: "guest" }, `This is ${r.by}'s release. ${m.artist} is a guest on it, so the rollout was mostly ${r.by}'s.`));
    timeline.replaceChildren(...releases(r, m.title));
  }).catch((e) => timeline.replaceChildren(el("p", { className: "quiet" }, e.message)));
}
const words = (a) => (a.length < 2 ? a.join("") : a.slice(0, -1).join(", ") + " and " + a.at(-1));
const row = (l) => el("div", { className: "links" }, l.map((x) => {
  const a = out(x.url, x.exact ? x.site : "Search " + x.site); if (!x.exact) a.className = "guess"; return a; }));

function scale(s) {
  const at = (v) => ({ left: v + "%" });
  return el("div", { className: "scale" }, el("h4", {}, s.name),
    el("div", {}, el("div", { className: "track", role: "img", ariaLabel: `${s.name}: your song is higher than ${s.yours}% of the pool, theirs ${s.theirs}%` },
      el("i", { className: "gap", style: { left: Math.min(s.yours, s.theirs) + "%", width: Math.abs(s.yours - s.theirs) + "%" } }),
      el("i", { className: "dot yours", style: at(s.yours) }), el("i", { className: "dot theirs", style: at(s.theirs) })),
    el("div", { className: "ends" }, el("span", {}, s.low), el("span", {}, s.high))),
    el("p", { className: "values" }, s.your_value ? [el("b", { className: "y" }, s.your_value), " and ", el("b", { className: "t" }, s.their_value), ". "] : "",
      `Closer to yours than ${s.close}% of songs. `, s.note));
}
const textures = (t) => el("ul", { className: "also" }, t.map((x) => el("li", {}, el("b", {}, x.name), ` (${x.what}): closer to yours than ${x.close}% of songs`)));
const method = () => el("details", {}, el("summary", {}, "How to read this"),
  el("p", {}, "Each line runs from the lowest to the highest song in your pool, so a dot at the far right means more than nearly every other song. The shorter the bar between the dots, the more alike the two are."),
  el("p", {}, "These measurements come from a 30-second clip and help explain a match. They aren't how it was picked when the music model is on: that model compares the whole sound at once and can't list its reasons. Trust your ears over both."));

/** What's known about the rollout, plus the ways to add to it. */
function rollout(box, m, b, w, still) {
  const again = async () => { try { const n = await api(`/api/why?song=${encodeURIComponent(song)}&row=${m.row}`); if (still()) { mark(n); rollout(box, m, b, n, still); } } catch (e) { fail(e); } };
  const mark = (n) => { m.studied = !!n.research; const old = b.querySelector(".m-studied"); if (n.research && !old) b.querySelector(".m-title").after(el("span", { className: "m-studied" }, "Rollout researched")); if (!n.research && old) old.remove(); };
  const edit = (entry) => box.replaceChildren(form(entry, m, w.checks, again, w.can_search && entry && (entry.unchecked || (entry.tally || {}).unread) ? checker(entry, m, box, again, still) : ""));
  if (w.job) return follow(box, m, w.job, again, still);
  if (w.research) {
    if (!w.research.mine) w.research.steps.forEach((s, i) => { s.check = w.entry.steps[i]?.check; });
    box.replaceChildren(...research(w.research));
    if (!w.research.mine && score(w.entry)) box.append(el("p", {}, score(w.entry)));
    if (!w.research.mine) box.append(el("div", { className: "acts" }, el("button", { type: "button", onclick: () => edit(w.entry) }, "Edit this research")));
    return;
  }
  if (w.entry) return edit(w.entry);
  const search = el("button", { type: "button", className: "main", onclick: async () => {
    search.disabled = true;
    try { const { job } = await post("/api/research", { row: m.row }); if (still()) follow(box, m, job, again, still); } catch (e) { search.disabled = false; fail(e); }
  } }, "Research this rollout");
  box.replaceChildren(el("p", {}, `You haven't researched ${m.artist}'s rollout yet.`),
    el("div", { className: "acts" }, w.can_search ? search : "", el("button", { type: "button", onclick: () => edit(null) }, "Write it yourself")),
    w.can_search ? el("p", { className: "quiet" }, "Searches the web and drafts the steps for you to check. It takes a minute or two and is billed to your Anthropic API key, with up to 6 web searches.")
      : el("p", { className: "quiet" }, "To have it drafted for you, stop the app and start it again with your Anthropic API key set. The README shows how."));
}
async function follow(box, m, job, again, still) {
  const line = el("p", { role: "status" }, "Starting…");
  box.replaceChildren(line, el("p", { className: "quiet" }, "You can look at other matches while this runs."));
  for (;;) {
    let s; try { s = await api("/api/job?id=" + job); } catch (e) { s = { error: e.message }; }
    if (!still()) return;
    if (s.error) { fail(new Error(s.error)); return again(); }
    if (s.done) return again();
    line.textContent = s.status + "…";
    await new Promise((r) => setTimeout(r, 700));
  }
}
const VERDICT = { supported: "Confirmed", undated: "Confirmed, except the date", partly: "Partly confirmed", contradicted: "The page disagrees", not_there: "Not on the page", unread: "Check by hand", no_source: "No source" };
/** What the source check found for one claim, with the page's own words. */
function verdict(c) {
  if (!c) return "";
  return el("div", { className: "check " + c.verdict }, el("strong", {}, VERDICT[c.verdict]), c.why ? " " + c.why : "", c.quote ? el("q", {}, c.quote) : "");
}
/** How the whole draft did, worst news first. */
function score(e) {
  const t = e.tally || {}, all = Object.values(t).reduce((a, x) => a + x, 0);
  if (!all) return "";
  const bits = [["contradicted", "conflicts with its source", "conflict with their source"], ["not_there", "isn't on the page it cites", "aren't on the page they cite"],
    ["partly", "is only partly backed", "are only partly backed"], ["undated", "is backed except for its date", "are backed except for their dates"],
    ["unread", "needs checking by hand", "need checking by hand"], ["no_source", "has no source", "have no source"]]
    .filter(([k]) => t[k]).map(([k, one, many]) => `${t[k]} ${t[k] === 1 ? one : many}`);
  return `${t.supported || 0} of ${all} claims confirmed.` + (bits.length ? ` ${words(bits)}.` : "");
}
function checker(e, m, box, again, still) {
  const b = el("button", { type: "button", onclick: async () => {
    b.disabled = true;
    try { const { job } = await post("/api/research/check", { row: m.row }); if (still()) follow(box, m, job, again, still); } catch (x) { b.disabled = false; fail(x); }
  } }, e.unchecked ? "Check the sources" : "Check again");
  return b;
}
const ANSWERS = [["unknown", "Haven't checked"], ["yes", "Yes"], ["no", "No"], ["none_found", "Found no sign"]];
function choose(options, value) {
  const s = el("select", {}, options.map(([v, name]) => el("option", { value: v }, name)));
  if (value && !options.some(([v]) => v === value)) s.append(el("option", { value }, value));
  s.value = value || options[0][0]; return s;
}
const field = (name, control, cls = "") => el("label", { className: cls }, el("span", {}, name), control);

/** The research form. Used for a draft to check, a saved entry to edit, or a blank page. */
function form(entry, m, checks, again, recheck) {
  const e = entry || { steps: [{ text: "", date: "", source: "" }], tactics: {}, format: "", label_status: "", label_name: "", notes: "", breakout: "" };
  const draft = entry && entry.status === "draft";
  const steps = el("ol", { className: "edit-steps" });
  const step = (s) => {
    const text = el("textarea", { rows: 2, value: s.text, ariaLabel: "What happened" }), when = el("input", { value: s.date, placeholder: "2025-03", ariaLabel: "Date" });
    const src = el("input", { value: s.source, placeholder: "https://…", ariaLabel: "Source link", type: "url" });
    const li = el("li", {}, text, el("div", {}, when, src, s.source ? out(s.source, "Open") : "", el("button", { type: "button", onclick: () => li.remove() }, "Remove")), verdict(s.check));
    // A check only vouches for the exact words it read.
    li.oninput = () => li.querySelector(".check")?.remove();
    li.read = () => ({ text: text.value, date: when.value, source: src.value }); return li;
  };
  steps.append(...e.steps.map(step));
  const format = choose([["", "Not set"], ["single", "Single"], ["EP", "EP"], ["album", "Album"], ["mixtape", "Mixtape"]], e.format);
  const status = choose([["", "Not set"], ["independent", "Independent"], ["indie label", "Indie label"], ["distributor deal", "Distributor deal"], ["major", "Major"]], e.label_status);
  const label = el("input", { value: e.label_name }), notes = el("textarea", { rows: 4, value: e.notes });
  const breakout = choose([["", "Not sure"], ["y", "Yes"], ["n", "No"]], e.breakout);
  const rows = checks.map(([name, column]) => {
    const t = e.tactics[column] || { answer: "unknown", detail: "", source: "" };
    const answer = choose(ANSWERS, t.answer), detail = el("input", { value: t.detail, placeholder: "Details", ariaLabel: name + ", details" }); answer.ariaLabel = name;
    return { node: el("li", {}, el("span", {}, name), answer, detail, t.source ? out(t.source, "Open source") : el("span"), verdict(t.check)), read: () => [column, { answer: answer.value, detail: detail.value, source: t.source }] };
  });
  const f = el("form", { className: "research" },
    el("p", { className: "lead" }, draft ? "Here's a draft. Fix or remove what isn't backed up, then save it." : "What happened, in order?"),
    entry && score(e) ? el("p", { className: "score" }, score(e)) : "", recheck ? el("div", { className: "acts" }, recheck, el("span", { className: "quiet" }, "Save any edits first. Each source is opened and searched for words that back the claim.")) : "",
    steps, el("button", { type: "button", onclick: () => { const s = step({ text: "", date: "", source: "" }); steps.append(s); s.querySelector("textarea").focus(); } }, "Add a step"),
    el("div", { className: "pairs" }, field("Format", format), field("Label status", status), field("Label name", label), field("Did it break through?", breakout)),
    el("h4", {}, "What they used"), el("ul", { className: "checks" }, rows.map((r) => r.node)), field("Notes", notes, "wide"),
    draft && e.used ? el("p", { className: "quiet" }, `Drafted with ${e.used.searches} web ${e.used.searches === 1 ? "search" : "searches"} and ${e.used.tokens.toLocaleString()} tokens${e.used.check_tokens ? `, then checked with ${e.used.check_tokens.toLocaleString()} more` : ""}. “Confirmed” means the quoted words are on the page. It can't tell you whether the page itself is right.`) : "",
    el("div", { className: "acts" }, el("button", { className: "main" }, "Save research"),
      entry && !draft ? el("button", { type: "button", onclick: again }, "Cancel") : "",
      el("button", { type: "button", onclick: async () => {
        if (!entry) return again();
        if (!confirm(draft ? "Discard this draft?" : "Delete this research?")) return;
        try { await post("/api/research/remove", { row: m.row }); again(); } catch (x) { fail(x); }
      } }, !entry ? "Cancel" : draft ? "Discard draft" : "Delete")));
  f.onsubmit = async (ev) => {
    ev.preventDefault();
    try {
      await post("/api/research/save", { row: m.row, form: { steps: [...steps.children].map((s) => s.read()), tactics: Object.fromEntries(rows.map((r) => r.read())),
        format: format.value, label_status: status.value, label_name: label.value, notes: notes.value, breakout: breakout.value } });
      again();
    } catch (x) { fail(x); }
  };
  return f;
}

function research(r) {
  const o = r.outcome, nodes = [];
  if (o.jump) nodes.push(el("div", { className: "jump" }, el("strong", {}, o.jump.toFixed(1) + "×"),
    el("span", {}, "monthly listeners in their best four months" + (o.start && o.now ? ` (${Math.round(o.start).toLocaleString()} in Dec 2024, ${Math.round(o.now).toLocaleString()} in Nov 2026)` : ""))));
  if (o.answer !== null) nodes.push(el("p", { className: "lead" }, (o.answer ? "You marked this as a breakout" : "You marked this as not a breakout") + (o.detail ? `: ${o.detail}.` : ".")));
  if (r.steps.length) nodes.push(el("ol", { className: "steps" }, r.steps.map((s) => el("li", {}, s.date ? el("b", {}, when(s.date) + ": ") : "", s.text, s.source ? [" ", out(s.source, "Source")] : "", s.check && s.check.verdict !== "supported" ? verdict({ ...s.check, quote: "" }) : ""))));
  const pairs = [...r.facts, ...r.did.map((d) => ({ label: d.label, value: d.detail || "Yes" }))];
  const plain = (l) => words(l.map((d) => d.toLowerCase().replace("tv", "TV").replace("dj ", "DJ ")));
  if (r.nosign.length) pairs.push({ label: "Found no sign of", value: plain(r.nosign) });
  if (r.didnt.length) pairs.push({ label: "Didn't use", value: plain(r.didnt) });
  nodes.push(el("dl", { className: "facts" }, pairs.flatMap((p) => [el("dt", {}, p.label), el("dd", {}, p.value)])));
  if (r.notes) nodes.push(el("div", { className: "sub" }, el("h4", {}, "Your notes"), el("p", {}, r.notes)));
  if (r.sources.length) nodes.push(el("p", { className: "sub" }, "Sources: ", r.sources.flatMap((s, i) => [i ? ", " : "", out(s, new URL(s).hostname.replace(/^www\./, ""))])));
  return nodes;
}
function releases(r, title) {
  if (!r.date) return [el("p", { className: "quiet" }, "Deezer has no release date for this song.")];
  const h = r.history, about = [r.on, r.by && "by " + r.by, r.label && "on " + r.label].filter(Boolean).join(" ");
  const strip = el("div", { className: "strip", ariaHidden: "true" },
    h.items.filter((i) => i.days).map((i) => el("i", { className: `${i.type} ${i.version ? "version" : ""}`, title: `${i.title}, ${date(i.date)}`, style: { left: 50 + (i.days / 365) * 50 + "%" } })),
    el("i", { className: "this", title, style: { left: "50%" } }), el("span", {}, "A year before"), el("span", {}, "This song"), el("span", {}, "A year after"));
  return [el("h4", {}, "Release timeline"), el("p", {}, `Out ${date(r.date)}. ${about ? about + ". " : ""}${h.said.join(" ")}`), strip,
    el("details", {}, el("summary", {}, `All ${h.items.length} releases in that window`),
      el("ul", { className: "releases" }, h.items.map((i) => el("li", { className: i.days ? "" : "this" }, el("span", {}, date(i.date)), el("span", {}, i.type === "ep" ? "EP" : i.type), i.link ? out(i.link, i.title) : el("span", {}, i.title))))),
    el("p", { className: "quiet" }, "Dates come from Deezer. Re-uploads can carry a later date than the original.")];
}

// ---- the address remembers which song is open
function route() { const id = location.hash.slice(1); if (/^[a-z0-9_]+$/.test(id)) open(id); else start(); }
$("home").onclick = (e) => { e.preventDefault(); if (location.hash) location.hash = ""; else start(); };
addEventListener("hashchange", route); route();

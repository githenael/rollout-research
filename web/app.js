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

let song = null, latest = 0, picked = 0, yoursUrl = null, yoursId = null;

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
  song = id; $("start").hidden = true; $("results").hidden = $("playing").hidden = false;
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
    const r = await work("/api/matches?" + q);
    if (mine !== latest) return;
    $("song-name").textContent = r.song.name; document.title = r.song.name + ", sound-alikes";
    $("list-note").textContent = !r.matches.length ? "Nobody fits those limits. Try a bigger audience or an earlier start."
      : r.weak ? "These are weak matches. A pool with more artists near this sound would help."
      : `Closest first, out of ${r.pool.toLocaleString()} songs. A perfect match scores 100.`;
    $("matches").replaceChildren(...r.matches.map((m) => {
      const b = el("button", { type: "button", onclick: () => { show(m, b); $("results").classList.add("show-detail"); if (matchMedia("(max-width: 52rem)").matches) scrollTo(0, 0); } },
        el("span", { className: "m-artist" }, m.artist), el("span", { className: "m-title" }, m.title),
        m.studied ? el("span", { className: "m-studied" }, "Rollout researched") : "",
        el("span", { className: "m-score" }, String(Math.round(m.similarity * 100))));
      return el("li", {}, b);
    }));
    if (r.matches.length) show(r.matches[0], $("matches").querySelector("button"));
  } catch (e) { if (mine === latest) fail(e); }
  if (mine === latest) $("wait").hidden = true;
}
$("filters").onchange = list; $("filters").onsubmit = (e) => e.preventDefault();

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
    el("div", { className: "head" }, cover, el("div", {}, el("h2", {}, m.artist), el("p", {}, m.title), play)), facts, why, roll, links);
  const q = `song=${encodeURIComponent(song)}&row=${m.row}`;
  let w;
  try { w = await api("/api/why?" + q); } catch (e) { return still() && fail(e); }
  if (!still()) return;

  const heard = el("p", { className: "heard" });
  why.append(el("p", { className: "lead" }, w.summary), heard,
    el("div", { className: "key" }, el("span", {}, el("i", { className: "dot yours" }), "Your song"), el("span", {}, el("i", { className: "dot theirs" }), m.artist)),
    ...w.scales.map(scale), textures(w.textures), method());
  roll.append(...research(w.research, m.artist));
  const timeline = el("div", { className: "sub" }, el("p", { className: "quiet" }, "Getting release dates from Deezer…")); roll.append(timeline);
  const people = el("div", { className: "links" }, el("span", { className: "quiet" }, "Looking up the artist's profiles…"));
  links.append(el("h4", {}, "The song"), row(w.song_links), el("h4", {}, "The artist"), people,
    el("p", { className: "quiet" }, "Filled buttons go straight to the page. Outlined ones open a search."));

  api("/api/heard?" + q).then((h) => { if (h.tags.length) heard.textContent = `The music model hears ${words(h.tags)} in both.`; else heard.remove(); }).catch(() => heard.remove());
  api("/api/links?" + q).then((l) => people.replaceWith(row(l))).catch((e) => people.replaceChildren(e.message));
  api("/api/release?" + q).then((r) => {
    if (r.cover) cover.src = safe(r.cover);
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

function research(r, artist) {
  if (!r) return [el("p", {}, `You haven't researched ${artist}'s rollout yet. Here's what their release dates show.`)];
  const o = r.outcome, nodes = [];
  if (o.jump) nodes.push(el("div", { className: "jump" }, el("strong", {}, o.jump.toFixed(1) + "×"),
    el("span", {}, "monthly listeners in their best four months" + (o.start && o.now ? ` (${Math.round(o.start).toLocaleString()} in Dec 2024, ${Math.round(o.now).toLocaleString()} in Nov 2026)` : ""))));
  if (o.answer !== null) nodes.push(el("p", { className: "lead" }, (o.answer ? "You marked this as a breakout" : "You marked this as not a breakout") + (o.detail ? `: ${o.detail}.` : ".")));
  if (r.steps.length) nodes.push(el("ol", { className: "steps" }, r.steps.map((s) => el("li", {}, s))));
  const pairs = [...r.facts, ...r.did.map((d) => ({ label: d.label, value: d.detail || "Yes" }))];
  if (r.didnt.length) pairs.push({ label: "Didn't use", value: words(r.didnt.map((d) => d.toLowerCase().replace("tv", "TV").replace("dj ", "DJ "))) });
  nodes.push(el("dl", { className: "facts" }, pairs.flatMap((p) => [el("dt", {}, p.label), el("dd", {}, p.value)])));
  if (r.notes) nodes.push(el("div", { className: "sub" }, el("h4", {}, "Your notes"), el("p", {}, r.notes)));
  if (r.sources.length) nodes.push(el("p", { className: "sub" }, "Sources: ", r.sources.flatMap((s, i) => [i ? ", " : "", out(s, new URL(s).hostname.replace(/^www\./, ""))])));
  return nodes;
}
function releases(r, title) {
  if (!r.date) return [el("p", { className: "quiet" }, "Deezer has no release date for this song.")];
  const h = r.history, about = [r.on, r.label && "on " + r.label].filter(Boolean).join(" ");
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

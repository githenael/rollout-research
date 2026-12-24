"""The sound-alike finder in your browser. Everything runs on this computer.

  python src/app.py

Drop in a song, then pick a match to see why it sounds similar, how it was released
and where to find the artist. Your song is never uploaded anywhere.
"""
import argparse, json, os, re, sys, tempfile, threading, time, uuid, webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np, requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import explain, researcher, rollout, verify
from build_pool import DATA, ROOT, get, load_pool
from features import fingerprint, load_clip
from sample import release_years
from soundalike import WEAK, best_model, find_matches, load_vectors, slug

WEB = os.path.join(ROOT, "web")
FILES = {"/": ("index.html", "text/html; charset=utf-8"), "/app.css": ("app.css", "text/css; charset=utf-8"),
         "/app.js": ("app.js", "text/javascript; charset=utf-8"), "/familjen-grotesk.woff2": ("familjen-grotesk.woff2", "font/woff2")}
MAX_UPLOAD = 400 * 1024 * 1024
AUDIO = (".wav", ".mp3", ".flac", ".aif", ".aiff", ".ogg")


class Problem(Exception):
    """Something to tell the person, in words they can act on."""


class Finder:
    def __init__(self, data=DATA, model=None):
        self.data, self.songs_dir = data, os.path.join(data, "songs")
        self.meta, self.prints = load_pool(data)
        self.book, self.digging = rollout.Notebook(data), {}
        self.marks_path, self.marks_lock = os.path.join(data, "marks.json"), threading.Lock()
        self.jobs, self.busy = {}, threading.Lock()     # listening uses every core, so one at a time
        if self.meta.empty: return
        self.prints = np.asarray(self.prints, np.float32)
        self.model = model or best_model(self.meta, data)
        self.vectors, self.prepare = load_vectors(self.model, self.meta, self.prints, data)
        self.years = lru_cache(maxsize=None)(release_years)

    # -- slow work runs in the background while the page asks how it's going
    def start(self, work, *args):
        job = uuid.uuid4().hex
        self.jobs[job] = state = dict(status="Starting", done=False)

        def run():
            try:
                state["result"] = work(lambda text: state.update(status=text), *args)
            except (Problem, LookupError) as e:
                state["error"] = str(e)
            except Exception as e:
                print(f"{type(e).__name__}: {e}", file=sys.stderr)
                state["error"] = f"Something went wrong ({type(e).__name__}). The Terminal window has the details."
            state["done"] = True
        threading.Thread(target=run, daemon=True).start()
        return dict(job=job)

    # -- songs
    def listen(self, say, path, name, skip=None):
        with self.busy:
            say("Measuring the song")
            try:
                clip = load_clip(path)
                if len(clip) < 22050 * 5 or not np.abs(clip).max() > 0: raise Problem("That file is silent or under 5 seconds long.")
                vec, tempo = fingerprint(clip)
            except Problem: raise
            except Exception: raise Problem("Couldn't read that file as audio. Try exporting it as a WAV or MP3.")
            query = vec
            if self.model == "msclap":
                say("Listening with the music model. The first song takes about a minute")
                from msclap_backend import embed_as_previews, embed_file
                query = embed_file(path, n_chunks=4) if skip else embed_as_previews(path)
        song = dict(id=slug(name), name=name, tempo=tempo, model=self.model, skip=skip, added=time.time(),
                    print=np.asarray(vec, float).tolist(), query=np.asarray(query, float).tolist())
        os.makedirs(self.songs_dir, exist_ok=True)
        with open(os.path.join(self.songs_dir, song["id"] + ".json"), "w") as f: json.dump(song, f)
        return dict(song=song["id"])

    def upload(self, say, path, name):
        try: return self.listen(say, path, name)
        finally: os.unlink(path)

    def released(self, say, words):
        say("Finding the song on Deezer")
        t = next((t for t in get("/search", q=words, limit=5).get("data", []) if t.get("preview")), None)
        if not t: raise Problem(f"Deezer has no preview for “{words}”. Try the artist and title together.")
        r = requests.get(t["preview"], timeout=20); r.raise_for_status()
        fd, path = tempfile.mkstemp(suffix=".mp3")
        with os.fdopen(fd, "wb") as f: f.write(r.content)
        try: return self.listen(say, path, f"{t['artist']['name']} {t['title']}", skip=t["artist"]["id"])
        finally: os.unlink(path)

    def song(self, song_id):
        if not re.fullmatch(r"[a-z0-9_]+", song_id or ""): raise Problem("No such song.")
        try:
            with open(os.path.join(self.songs_dir, song_id + ".json")) as f: s = json.load(f)
        except OSError: raise Problem("That song isn't saved here any more. Add it again.")
        if s["model"] != self.model: raise Problem("That song was added with a different model. Add it again.")
        return s

    def recent(self):
        out = []
        for f in os.listdir(self.songs_dir) if os.path.isdir(self.songs_dir) else []:
            try: s = self.song(f.removesuffix(".json"))
            except (Problem, ValueError, KeyError): continue
            out.append(dict(id=s["id"], name=s["name"], added=s["added"]))
        return sorted(out, key=lambda s: -s["added"])[:8]

    # -- matches
    def matches(self, say, song_id, max_fans, min_year, same_tempo):
        s = self.song(song_id)
        say("Checking when the closest artists started" if min_year else "Comparing")
        found = find_matches(self.meta, self.vectors, self.prepare(np.array(s["query"], np.float32)), k=20, max_fans=max_fans,
                             min_year=min_year, tempo=s["tempo"] if same_tempo else None,
                             skip_artists=(s["skip"],) if s["skip"] else (), years=self.years)
        if found.empty and min_year and self.years.cache_info().currsize and rollout_offline():
            raise Problem("Couldn't reach Deezer to check when artists started. Set “Started” to any year, or try again shortly.")
        rows = [dict(row=int(m.row), artist=m.artist, title=m.title, similarity=float(m.similarity), fans=int(m.fans),
                     lane=str(m.lane).replace("_", " "), studied=rollout.research(m.artist, self.research) is not None)
                for m in found.itertuples()]
        marks = self.marks().get(song_id, {})
        for r in rows: r["mark"] = marks.get(self.key(r["row"]), {}).get("mark", "")
        return dict(song=dict(id=s["id"], name=s["name"], tempo=round(s["tempo"])), matches=rows,
                    weak=bool(rows) and rows[0]["similarity"] < WEAK, model=self.model, pool=len(self.meta), tally=self.tally(song_id))

    # -- your ear: which matches sound right
    def key(self, row): return str(int(self.meta.track_id.iloc[row]))

    def marks(self):
        try:
            with open(self.marks_path) as f: return json.load(f)
        except FileNotFoundError: return {}

    def mark(self, song_id, row, mark, similarity):
        self.song(song_id); self.track(row)
        if mark not in ("yes", "no", ""): raise Problem("Unknown mark.")
        with self.marks_lock:
            marks = self.marks(); mine = marks.setdefault(song_id, {})
            if mark: mine[self.key(row)] = dict(mark=mark, similarity=float(similarity), model=self.model)
            else: mine.pop(self.key(row), None)
            rollout.write_json(self.marks_path, marks)
        return self.tally(song_id)

    def tally(self, song_id):
        given = [m["mark"] for m in self.marks().get(song_id, {}).values()]
        return dict(yes=given.count("yes"), judged=len(given))

    def kept(self, song_id):
        """Every match you marked as right, whatever the filters say."""
        s = self.song(song_id)
        mine = {k: m for k, m in self.marks().get(song_id, {}).items() if m["mark"] == "yes"}
        rows, seen = [], set()
        for row in np.flatnonzero(self.meta.track_id.astype(str).isin(mine)):
            t, k = self.meta.iloc[row], self.key(row)
            if k in seen: continue      # a song can sit in two lanes
            seen.add(k)
            rows.append(dict(row=int(row), artist=t.artist, title=t.title, similarity=mine[k]["similarity"], fans=int(t.fans),
                             lane=str(t.lane).replace("_", " "), studied=rollout.research(t.artist, self.research) is not None, mark="yes"))
        return dict(song=dict(id=s["id"], name=s["name"], tempo=round(s["tempo"])), matches=sorted(rows, key=lambda r: -r["similarity"]),
                    weak=False, model=self.model, pool=len(self.meta), tally=self.tally(song_id))

    # -- researching a rollout
    def dig(self, row):
        """Start the web research for one song, or rejoin it if it's already running."""
        t = self.track(row)
        if not researcher.has_key(): raise Problem("There's no API key. Stop the app, set ANTHROPIC_API_KEY, and start it again.")
        if rollout.research(t.artist, self.research): raise Problem("You already have research on this artist.")
        running = self.digging.get(int(t.artist_id))
        if running and not self.jobs[running["job"]]["done"]: return running
        self.digging[int(t.artist_id)] = job = self.start(self._dig, t)
        return job

    def _dig(self, say, t):
        say("Getting release dates")
        found = rollout.release(int(t.track_id), int(t.artist_id))
        draft = researcher.research(say, t.artist, t.title, found, f"https://www.deezer.com/track/{int(t.track_id)}")
        # Saved right away: it was paid for, so closing the page mustn't lose it.
        self.book.put(t.artist, dict(draft, status="draft", song=t.title))
        return self._check(say, t, found)

    def check_sources(self, row):
        """Check a draft or saved research against its sources."""
        t = self.track(row)
        if not researcher.has_key(): raise Problem("There's no API key. Stop the app, set ANTHROPIC_API_KEY, and start it again.")
        if not self.book.get(t.artist): raise Problem("There's nothing to check yet.")
        running = self.digging.get(int(t.artist_id))
        if running and not self.jobs[running["job"]]["done"]: return running
        self.digging[int(t.artist_id)] = job = self.start(lambda say: self._check(say, t, rollout.release(int(t.track_id), int(t.artist_id))))
        return job

    def _check(self, say, t, found):
        entry = self.book.get(t.artist)
        checked, tokens = verify.check(say, entry, t.artist, entry.get("song", t.title), found)
        used = dict(entry.get("used") or {}); used["check_tokens"] = used.get("check_tokens", 0) + tokens
        self.book.put(t.artist, dict(checked, used=used))
        return dict(ok=True)

    def save_research(self, row, form):
        t = self.track(row); old = self.book.get(t.artist) or {}
        entry = dict(rollout.tidy(form), status="saved", song=old.get("song", t.title), used=old.get("used"), verified=old.get("verified", {}))
        if not entry["steps"] and not entry["notes"]: raise Problem("Add at least one step or a note before saving.")
        self.book.put(t.artist, entry)
        return dict(ok=True)

    @property
    def research(self): return os.path.join(self.data, "rollout_coding.csv")

    def track(self, row):
        if not 0 <= row < len(self.meta): raise Problem("No such track.")
        return self.meta.iloc[row]

    def why(self, song_id, row):
        s, t = self.song(song_id), self.track(row)
        out = explain.explain(s["print"], s["tempo"], self.prints, self.meta.tempo.to_numpy(float), row)
        out["research"] = rollout.research(t.artist, self.research)
        running = self.digging.get(int(t.artist_id))
        out["job"] = running["job"] if running and not self.jobs[running["job"]]["done"] else ""
        out["entry"] = verify.annotate(self.book.get(t.artist))
        out["checks"] = researcher.CHECKS
        out["can_search"] = researcher.has_key()
        out["song_links"] = rollout.song_links(int(t.track_id), t.artist, t.title)
        out["lane"], out["fans"] = str(t.lane).replace("_", " "), int(t.fans)
        return out

    def heard(self, song_id, row):
        """What the music model hears in both songs. Slow the first time, so asked for separately."""
        s = self.song(song_id); self.track(row)
        if self.model != "msclap": return dict(tags=[])
        with self.busy: tags = explain.tag_vectors(self.data)
        return dict(tags=explain.shared_tags(self.prepare(np.array(s["query"], np.float32)), self.vectors, row, tags))


def rollout_offline():
    from build_pool import problem
    return problem[0] is not None


ACTIONS = {
    "/api/mark": lambda f, b: f.mark(b["song"], int(b["row"]), b["mark"], b["similarity"]),
    "/api/research": lambda f, b: f.dig(int(b["row"])),
    "/api/research/check": lambda f, b: f.check_sources(int(b["row"])),
    "/api/research/save": lambda f, b: f.save_research(int(b["row"]), b["form"]),
    "/api/research/remove": lambda f, b: f.book.put(f.track(int(b["row"])).artist, None) or dict(ok=True),
}


def handler(finder, port):
    allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *a): pass

        def send(self, body, kind="application/json", status=200):
            if not isinstance(body, bytes): body = json.dumps(body, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store"); self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers(); self.wfile.write(body)

        def answer(self, act):
            # Other websites open in the same browser must not be able to use this server.
            if self.headers.get("Host") not in allowed:
                self.close_connection = True
                return self.send(dict(error="Open this page at localhost."), status=403)
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            try: act(url.path, q)
            except (Problem, LookupError) as e: self.send(dict(error=str(e)), status=404)
            except (ValueError, KeyError, TypeError, AttributeError): self.send(dict(error="That request didn't make sense."), status=400)
            except (BrokenPipeError, ConnectionResetError): pass
            except Exception as e:
                print(f"{type(e).__name__}: {e}", file=sys.stderr)
                self.send(dict(error="Something went wrong. The Terminal window has the details."), status=500)

        def do_GET(self): self.answer(self.read)
        def do_POST(self): self.answer(self.write)

        def read(self, path, q):
            if path in FILES:
                name, kind = FILES[path]
                with open(os.path.join(WEB, name), "rb") as f: return self.send(f.read(), kind)
            if path == "/api/start":
                return self.send(dict(pool=len(finder.meta), recent=[] if finder.meta.empty else finder.recent(),
                                      research=os.path.exists(finder.research)))
            if finder.meta.empty: raise Problem("There's no pool to search yet.")
            if path == "/api/job": return self.send(finder.jobs[q["id"]])
            if path == "/api/matches":
                number = lambda k: int(q[k]) if q.get(k) else None
                return self.send(finder.start(finder.matches, q["song"], number("max_fans"), number("min_year"), q.get("tempo") == "1"))
            if path == "/api/kept": return self.send(finder.kept(q["song"]))
            row = int(q["row"]); t = finder.track(row)
            if path == "/api/why": return self.send(finder.why(q["song"], row))
            if path == "/api/heard": return self.send(finder.heard(q["song"], row))
            if path == "/api/release": return self.send(rollout.release(int(t.track_id), int(t.artist_id)))
            if path == "/api/links": return self.send(rollout.artist_links(int(t.artist_id), t.artist))
            if path == "/api/preview": return self.send(dict(url=rollout.preview(int(t.track_id))))
            self.send(dict(error="Not found."), status=404)

        def write(self, path, q):
            # A custom header can't be sent from another website without this server's consent.
            if self.headers.get("X-Soundalike") != "1":
                self.close_connection = True
                return self.send(dict(error="Not allowed."), status=403)
            size = int(self.headers.get("Content-Length") or 0)
            if path in ACTIONS and not finder.meta.empty:
                if size > 200_000:
                    self.close_connection = True; raise Problem("That's too much text to save.")
                body = json.loads(self.rfile.read(size) or b"{}")
                return self.send(ACTIONS[path](finder, body))
            if finder.meta.empty or path != "/api/songs" or size > MAX_UPLOAD:
                self.close_connection = True     # the body is left unread
                raise Problem("That file is over 400 MB." if size > MAX_UPLOAD else "Not found.")
            if q.get("find"):
                return self.send(finder.start(finder.released, q["find"][:200]))
            name = os.path.basename(unquote(q.get("name", "song")))
            stem, ext = os.path.splitext(name)
            if ext.lower() not in AUDIO:
                self.close_connection = True
                raise Problem(f"Can't read {ext or 'that kind of'} files. Export the song as WAV, MP3 or FLAC.")
            fd, tmp = tempfile.mkstemp(suffix=ext.lower())
            with os.fdopen(fd, "wb") as f:
                while size > 0:
                    chunk = self.rfile.read(min(size, 1 << 20))
                    if not chunk: break
                    f.write(chunk); size -= len(chunk)
            if size:
                os.unlink(tmp); raise Problem("The upload was cut off. Try again.")
            self.send(finder.start(finder.upload, tmp, stem[:120]))

    return Handler


def serve(finder, port):
    """A server on this computer only. Port 0 picks a free one."""
    server = ThreadingHTTPServer(("127.0.0.1", port), BaseHTTPRequestHandler)
    server.RequestHandlerClass = handler(finder, server.server_address[1])
    server.daemon_threads = True
    return server


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--model", choices=["fingerprint", "msclap"], help="default: msclap if it's installed")
    ap.add_argument("--no-browser", action="store_true", help="don't open a browser window")
    a = ap.parse_args(argv)
    finder = Finder(model=a.model)
    try: server = serve(finder, a.port)
    except OSError: raise SystemExit(f"Port {a.port} is taken. The app may already be open; if not, add --port {a.port + 1}")
    url = f"http://localhost:{server.server_address[1]}"
    print(f"Open {url}\nPress Ctrl-C here to stop.", flush=True)
    if not a.no_browser: webbrowser.open(url)
    try: server.serve_forever()
    except KeyboardInterrupt: print("\nStopped.")


if __name__ == "__main__":
    main()

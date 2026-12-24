"""What we know about how a song was released: your own research, Deezer's dates, and links."""
import csv, datetime as dt, json, os, re, tempfile, threading, time
from functools import lru_cache
from urllib.parse import quote, urlparse

import requests

from build_pool import DATA, get

RESEARCH = os.path.join(DATA, "rollout_coding.csv")
MB = "https://musicbrainz.org/ws/2/"
AGENT = {"User-Agent": "rollout-research/1.0 (https://github.com/githenael/rollout-research)"}
_mb_lock, _mb_last = threading.Lock(), [0.0]


# ---- your research -------------------------------------------------------------------

EMPTY = ("", "?", "none", "none found")


def _answer(value):
    """Split a coded cell such as "y (FADER, FACT)" into yes/no/None and the detail."""
    v = (value or "").strip()
    if not v or v.startswith("?") or v in EMPTY:
        return None, ""
    m = re.match(r"^([yn])(\?)?(?:\b|$)\s*(.*)$", v, re.I)
    if not m:
        return True, v
    detail = m[3].strip()
    if detail.startswith("(") and detail.endswith(")"): detail = detail[1:-1]
    if m[2]: detail = f"{detail} (not sure)".strip() if detail else "not sure"
    return m[1].lower() == "y", detail


def _cap(text):
    return text[:1].upper() + text[1:]


def _number(value):
    try: return float(str(value).replace(",", ""))
    except ValueError: return None


TACTICS = [   # question, column, columns that add detail
    ("Teased it on short video", "teaser_shortform_y_n", ["teaser_platform", "teaser_format"]),
    ("Features", "features_y_n", ["feature_size"]),
    ("Video or visualizer", "visualizer_or_video_y_n", []),
    ("Press", "press_y_n", []),
    ("Editorial playlist", "playlist_editorial_y_n", []),
    ("Live session", "live_session_y_n", []),
    ("DJ or club premiere", "dj_or_club_premiere_y_n", []),
    ("Freestyle next to the single", "freestyle_alongside_single_y_n", []),
    ("TV, film or game placement", "sync_y_n", []),
    ("Merch or vinyl", "merch_or_vinyl_y_n", []),
    ("Persona", "persona_device", []),
]


def research(artist, path=None):
    """Your row for an artist in plain words, or None if you haven't studied them.

    Your own spreadsheet wins over research saved in the app."""
    path = path or RESEARCH
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8-sig") as f:
            row = next((r for r in csv.DictReader(f) if _same(r.get("artist"), artist)), None)
        if row: return describe(row)
    entry = Notebook(os.path.dirname(path)).get(artist)
    return describe(entry_row(entry), entry) if entry and entry["status"] == "saved" else None


def _same(a, b):
    return (a or "").strip().casefold() == (b or "").strip().casefold()


def entry_row(entry):
    """Research saved in the app, as a row with the spreadsheet's columns."""
    row = dict(artist=entry["artist"], breakout_y_n=entry["breakout"], release_type=entry["format"],
               label_status=entry["label_status"], label_name=entry["label_name"], notes=entry["notes"],
               breakout_release=" -> ".join(s["text"].replace("->", "then") for s in entry["steps"]))
    for column, t in entry["tactics"].items():
        code = {"yes": "y", "no": "n", "none_found": "n?"}.get(t["answer"], "")
        row[column] = f"{code} ({t['detail']})" if code and t["detail"] else code
    urls = [s["source"] for s in entry["steps"]] + [t["source"] for t in entry["tactics"].values()]
    row["sources"] = " ; ".join(dict.fromkeys(u for u in urls if u))
    return row


class Notebook:
    """Research written in the app, kept in data/rollouts.json, apart from your spreadsheet."""
    lock = threading.Lock()

    def __init__(self, data=DATA):
        self.path = os.path.join(data, "rollouts.json")

    def read(self):
        try:
            with open(self.path, encoding="utf-8") as f: return json.load(f)
        except FileNotFoundError:
            return {}

    def get(self, artist):
        return self.read().get(artist.strip().casefold())

    def put(self, artist, entry):
        """Save an entry, or remove it with None."""
        with self.lock:
            book = self.read()
            if entry is None: book.pop(artist.strip().casefold(), None)
            else: book[artist.strip().casefold()] = dict(entry, artist=artist)
            write_json(self.path, book)


def write_json(path, value):
    """Write to a side file first, so a crash can't leave half a file."""
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f: json.dump(value, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def tidy(form):
    """A form sent by the page, cut down to the known fields and safe values."""
    text = lambda v, n=600: str(v or "").strip()[:n]
    link = lambda v: text(v, 2000) if web_url(text(v, 2000)) else ""
    pick = lambda v, options: v if v in options else ""
    steps = [dict(text=text(s.get("text")), date=text(s.get("date"), 10), source=link(s.get("source"))) for s in form.get("steps", [])[:40]]
    given = form.get("tactics", {})
    return dict(steps=[s for s in steps if s["text"]], format=text(form.get("format"), 40), label_status=text(form.get("label_status"), 80),
                label_name=text(form.get("label_name"), 120), notes=text(form.get("notes"), 4000), breakout=pick(form.get("breakout"), ("y", "n")),
                tactics={column: dict(answer=pick(given.get(column, {}).get("answer"), ("yes", "no", "none_found")) or "unknown",
                                      detail=text(given.get(column, {}).get("detail")), source=link(given.get(column, {}).get("source")))
                         for _, column, _ in TACTICS if column != "persona_device"})


def describe(row, entry=None):
    """A row in plain words, for the page."""
    cell = lambda k: "" if (row.get(k) or "").strip() in EMPTY else row[k].strip()
    say = lambda k: re.sub(r"\s*->\s*", ", then ", cell(k)).replace("tiktok", "TikTok").replace("instagram", "Instagram")
    did, didnt, nosign = [], [], []
    for label, column, extra in TACTICS:
        yes, detail = _answer(row.get(column))
        if yes:
            more = [detail] + [say(c) for c in extra]
            did.append(dict(label=label, detail=_cap("; ".join(m for m in more if m))))
        elif yes is False and column != "persona_device":
            # "n?" means looked and found nothing, which is weaker than a real no.
            (nosign if (row[column] or "").strip().lower().startswith("n?") else didnt).append(label)
    weeks = _number(cell("teaser_weeks_before").lstrip("~"))
    steps = [s.strip() for s in cell("breakout_release").split("->") if s.strip()]
    videos = cell("tiktok_sound_videos")
    facts = [("The release", steps[0] if len(steps) == 1 and not entry else ""), ("Released", cell("release_date")),
             ("Format", cell("release_type")),
             ("Teased", f"about {weeks:.0f} weeks before release" if weeks else ""),
             ("Singles before it", cell("n_singles_before")),
             ("Label", ", ".join(x for x in (say("label_status"), cell("label_name")) if x)),
             ("What tied it together", cell("coherence_device")),
             ("Top TikTok sound", ", ".join(x for x in (cell("tiktok_top_sound"),
                 f"{videos} videos" if videos.replace(",", "").isdigit() else videos) if x)),
             ("How people used it", cell("tiktok_trend_format"))]
    start, now = _number(cell("cm_listeners_start_dec2024")), _number(cell("cm_listeners_now_nov2026"))
    return dict(outcome=dict(answer=_answer(row.get("breakout_y_n"))[0], detail=_answer(row.get("breakout_y_n"))[1],
                             jump=_number(cell("cm_best_4mo_jump_x")), window=cell("cm_jump_window"),
                             start=start, now=now),
                steps=[dict(text=_cap(s["text"]), date=s["date"], source=s["source"]) for s in entry["steps"]] if entry
                      else [dict(text=_cap(s), date="", source="") for s in steps] if len(steps) > 1 else [],
                facts=[dict(label=a, value=_cap(b)) for a, b in facts if b], did=did, didnt=didnt, nosign=nosign, mine=entry is None, notes=cell("notes"),
                sources=[u for u in re.split(r"[\s;]+", cell("sources")) if web_url(u)])


# ---- release history from Deezer -----------------------------------------------------

def _date(text):
    try:
        d = dt.date.fromisoformat((text or "")[:10])
        return d if d.year > 1900 else None
    except ValueError:
        return None


def _base(title):
    """A title without its (feat. ...) / [Remix] endings, to spot versions of one song."""
    return re.sub(r"\s*[\(\[].*$|\s+-\s+.*$", "", title).strip().casefold()


def history(releases, song_title, when, today=None, days=365):
    """The releases around one song, and what the pattern was, in sentences."""
    today = today or dt.date.today()
    seen, items = set(), []
    for r in sorted(releases, key=lambda r: r.get("release_date") or ""):
        d = _date(r.get("release_date"))
        key = (r["title"].casefold(), r.get("record_type"))
        if not d or key in seen or abs((d - when).days) > days:
            continue
        seen.add(key)
        items.append(dict(title=r["title"], type=r.get("record_type") or "release", date=d.isoformat(),
                          days=(d - when).days, link=r.get("link", ""),
                          version=bool(_base(song_title)) and _base(r["title"]) == _base(song_title)))
    before = [i for i in items if i["days"] < 0]
    after = [i for i in items if i["days"] > 0]
    said = []
    if before:
        gaps = [b["days"] - a["days"] for a, b in zip(before, before[1:] + [dict(days=0)])]
        said.append(f"{_count(len(before), 'release')} in the year before, about every {_weeks(sorted(gaps)[len(gaps) // 2])}."
                    if len(before) > 1 else f"One release in the year before, {_weeks(-before[0]['days'])} earlier.")
    else:
        said.append("Nothing else out in the year before.")
    versions = [i for i in after if i["version"]]
    if versions:
        said.append(f"{_count(len(versions), 'more version')} of the song followed, "
                    f"the first {_weeks(versions[0]['days'])} later.")
    bigger = next((i for i in after if i["type"] in ("album", "ep") and not i["version"]), None)
    if bigger:
        said.append(f"{'An EP' if bigger['type'] == 'ep' else 'An album'}, {bigger['title']}, "
                    f"came {_weeks(bigger['days'])} after it.")
    elif (today - when).days < days:
        said.append("It's under a year old, so this may not be the full story.")
    elif not after:
        said.append("Nothing followed in the next year.")
    return dict(items=items, said=said)


def _count(n, word):
    words = ["No", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]
    return f"{words[n] if n < 10 else n} {word}{'' if n == 1 else 's'}"


def _weeks(days):
    if days < 14: return "a day" if days == 1 else "the same day" if days == 0 else f"{days} days"
    return f"{round(days / 7)} weeks" if days < 120 else f"{round(days / 30.4)} months"


@lru_cache(maxsize=512)
def release(track_id, artist_id):
    """Cover, preview, date, label and surrounding releases for one song."""
    track = get(f"/track/{track_id}")
    if not track.get("id"):
        raise LookupError("Deezer isn't answering right now, or no longer has this song.")
    album = get(f"/album/{track['album']['id']}") if track.get("album") else {}
    main = track.get("artist") or {}
    when = _date(track.get("release_date")) or _date(album.get("release_date"))
    releases, page = [], get(f"/artist/{artist_id}/albums", limit=100)
    while page.get("data"):
        releases += page["data"]
        if len(releases) >= min(page.get("total", 0), 300): break
        page = get(f"/artist/{artist_id}/albums", limit=100, index=len(releases))
    kind = album.get("record_type") or ""
    on = {"single": "Single", "ep": "Track on an EP", "album": "Album track"}.get(kind, "")
    return dict(date=when.isoformat() if when else "", on=on, album=album.get("title", ""),
                label=album.get("label", ""), cover=album.get("cover_medium", ""), credits=[c["name"] for c in track.get("contributors") or [] if c.get("name")],
                tracks=[t["title"] for t in (album.get("tracks") or {}).get("data", [])],
                by=main["name"] if main.get("id") and main["id"] != artist_id else "",
                history=history(releases, track.get("title", ""), when) if when else None)


def preview(track_id):
    """Preview links expire within hours, so always ask for a fresh one."""
    return get(f"/track/{track_id}").get("preview", "")


# ---- links ---------------------------------------------------------------------------

HOSTS = {"instagram.com": "Instagram", "tiktok.com": "TikTok", "youtube.com": "YouTube", "x.com": "X",
         "twitter.com": "X", "open.spotify.com": "Spotify", "soundcloud.com": "SoundCloud",
         "bandcamp.com": "Bandcamp", "music.apple.com": "Apple Music", "facebook.com": "Facebook"}
ORDER = ["Instagram", "TikTok", "YouTube", "Spotify", "Apple Music", "SoundCloud", "Bandcamp", "X", "Website"]


def web_url(u):
    try: p = urlparse(u or "")
    except ValueError: return False
    return p.scheme in ("http", "https") and bool(p.hostname)


def _mb(path, **params):
    """One MusicBrainz request. They ask for no more than one a second."""
    for attempt in range(3):
        with _mb_lock:
            time.sleep(max(0, 1.1 - (time.time() - _mb_last[0])))
            try:
                r = requests.get(MB + path, params={**params, "fmt": "json"}, headers=AGENT, timeout=12)
            except requests.RequestException:
                r = None
            _mb_last[0] = time.time()
        if r is not None and r.status_code == 404: return None
        if r is not None and r.ok: return r.json()
        time.sleep(2 * attempt)
    raise LookupError("MusicBrainz is busy")


def pick_links(relations):
    """The artist's own profiles, one per site, from MusicBrainz's list."""
    found = {}
    for rel in relations:
        url = (rel.get("url") or {}).get("resource", "")
        if rel.get("ended") or not web_url(url): continue
        host = urlparse(url).hostname.removeprefix("www.").removeprefix("m.")
        site = next((n for h, n in HOSTS.items() if host == h or host.endswith("." + h)), None)
        if site is None and rel.get("type") == "official homepage": site = "Website"
        if site in ORDER: found.setdefault(site, url)
    return [dict(site=s, url=found[s], exact=True) for s in ORDER if s in found]


_artist_links = {}

def artist_links(artist_id, name):
    """Exact profiles where MusicBrainz ties them to this Deezer artist; searches otherwise.

    Looking up by Deezer id, not name, means a same-named stranger can't slip in.
    """
    if artist_id not in _artist_links:
        try:
            page = _mb("url", resource=f"https://www.deezer.com/artist/{artist_id}", inc="artist-rels")
            ids = [r["artist"]["id"] for r in (page or {}).get("relations", []) if r.get("artist")]
            found = (_mb(f"artist/{ids[0]}", inc="url-rels") or {}).get("relations", []) if len(set(ids)) == 1 else []
            _artist_links[artist_id] = pick_links(found)
        except LookupError:
            return _fill([], name)          # busy: don't remember the miss
    return _fill(_artist_links[artist_id], name)


def _fill(links, name):
    q, have = quote(name), {l["site"] for l in links}
    searches = {"Instagram": f"https://www.google.com/search?q={quote(name + ' artist instagram')}",
                "TikTok": f"https://www.tiktok.com/search?q={q}",
                "YouTube": f"https://www.youtube.com/results?search_query={quote(name + ' artist')}"}
    return links + [dict(site=s, url=u, exact=False) for s, u in searches.items() if s not in have]


def song_links(track_id, artist, title):
    q = quote(f"{artist} {title}")
    return [dict(site="More streaming apps", url=f"https://song.link/d/{track_id}", exact=True),
            dict(site="Deezer", url=f"https://www.deezer.com/track/{track_id}", exact=True),
            dict(site="YouTube", url=f"https://www.youtube.com/results?search_query={q}", exact=False),
            dict(site="Spotify", url=f"https://open.spotify.com/search/{q}", exact=False)]

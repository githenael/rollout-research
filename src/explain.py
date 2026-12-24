"""Say, in plain words, why two songs sound alike.

Every trait is measured the same way for your song and for the pool, then turned
into percentiles, so "low end: 90" means heavier than 90% of the pool.
"""
import json, os

import numpy as np

# name, position in the fingerprint, words for the two ends, how to print the raw value
SCALES = [
    ("Low end", 48, "light", "heavy", lambda v: f"{100 * v:.0f}% of the sound"),
    ("Brightness", 45, "dark", "bright", lambda v: f"{v:,.0f} Hz"),
    ("Attack", 49, "soft", "punchy", lambda v: ""),
    ("Loudness", 51, "quiet", "loud", lambda v: f"{20 * np.log10(max(v, 1e-6)):.0f} dB"),
]
# Traits made of many numbers have no single scale, only "how close".
TEXTURES = [
    ("Tone color", slice(1, 13), "the character of the instruments and voices"),
    ("Movement", slice(14, 26), "how much the sound changes from moment to moment"),
    ("Harmony", slice(33, 45), "how many notes are in play at once, in any key"),
]
CLOSE, FAR = 80, 40    # closer than 80% of the pool is a real likeness; under 40% is a difference

# What the music model listens for. It was trained to match sounds to descriptions.
TAGS = ["trap", "melodic rap", "boom bap hip hop", "UK drill", "UK rap", "grime", "afroswing", "afrobeats",
        "amapiano", "afro house", "dancehall", "reggaeton", "house music", "techno", "UK garage", "jersey club",
        "contemporary R&B", "neo soul", "70s soul", "funk", "disco", "gospel", "jazz", "indie rock",
        "alternative rock", "punk", "psychedelic rock", "indie pop", "pop", "electronic pop", "ambient", "folk"]


def tempo_distance(a, b):
    """How far apart two tempos are, counting half and double time as the same."""
    a, b = np.asarray(a, float), float(b)
    return np.min([np.abs(np.log2(np.maximum(a, 1) * m / b)) for m in (0.5, 1, 2)], axis=0)


def percentile(values, v):
    values = values[~np.isnan(values)]
    return int(round(100 * (np.mean(values < v) + np.mean(values == v) / 2)))


def closer_than(distances, d):
    """Share of the pool that is further from your song than this track is."""
    return int(np.floor(100 * np.nanmean(distances > d)))


def explain(song_vec, song_tempo, pool, tempos, row):
    """Compare your song to one pool track. ``pool`` holds raw fingerprints."""
    pool, song = np.asarray(pool, float), np.asarray(song_vec, float)
    std = np.maximum(np.nanstd(pool, axis=0), 1e-6)
    theirs = pool[row]
    gaps = tempo_distance(tempos, song_tempo)
    t = float(tempos[row])
    note = ""
    if abs(np.log2(t / song_tempo)) > 0.5:
        note = "Half or double time: the pulse still lines up." if gaps[row] < 0.12 else ""
    scales = [dict(name="Tempo", low="slow", high="fast", yours=percentile(np.asarray(tempos, float), song_tempo),
                   theirs=percentile(np.asarray(tempos, float), t), your_value=f"{song_tempo:.0f} BPM",
                   their_value=f"{t:.0f} BPM", close=closer_than(gaps, gaps[row]), note=note)]
    for name, i, low, high, show in SCALES:
        d = np.abs(pool[:, i] - song[i])
        scales.append(dict(name=name, low=low, high=high, yours=percentile(pool[:, i], song[i]),
                           theirs=percentile(pool[:, i], theirs[i]), your_value=show(song[i]),
                           their_value=show(theirs[i]), close=closer_than(d, d[row]), note=""))
    textures = []
    for name, part, what in TEXTURES:
        d = np.sqrt((((pool[:, part] - song[part]) / std[part]) ** 2).sum(1))
        textures.append(dict(name=name, what=what, close=closer_than(d, d[row])))
    return dict(scales=scales, textures=textures, summary=summary(scales, textures))


def join(words):
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def summary(scales, textures):
    """One or two sentences: what they share, then what sets them apart."""
    shared, differ = [], []
    # Loudness mostly reflects mastering, so it's the last thing worth mentioning.
    level, scales = [s for s in scales if s["name"] == "Loudness"], [s for s in scales if s["name"] != "Loudness"]
    for s in scales + level:
        middle = (s["yours"] + s["theirs"]) / 2
        if s["close"] >= CLOSE:
            if s["name"] == "Tempo":
                shared.append("a matching pulse" if s["note"] else f"a tempo near {s['your_value']}")
            elif middle >= 65 or middle <= 35:
                shared.append(f"a "
                              f"{s['high'] if middle >= 65 else s['low']} {NOUNS[s['name']]}")
            else:
                shared.append(f"similar {s['name'].lower()}")
        elif s["close"] < FAR:
            more = s["theirs"] > s["yours"]
            differ.append(f"{COMPARE[s['high'] if more else s['low']]}")
    alike = [t["name"].lower() for t in sorted(textures, key=lambda t: -t["close"]) if t["close"] >= CLOSE]
    at = len(shared) - any(s["close"] >= CLOSE for s in level)
    shared[at:at] = [f"similar {name}" for name in alike]
    out = [f"They share {join(shared[:4])}."] if shared else ["No single trait stands out; the likeness is in the overall mix."]
    if differ:
        out.append(f"Theirs is {join(differ[:3])}.")
    return " ".join(out)


NOUNS = {"Low end": "low end", "Brightness": "tone", "Attack": "attack", "Loudness": "level"}
COMPARE = {"slow": "slower", "fast": "faster", "light": "lighter on low end", "heavy": "heavier on low end",
           "dark": "darker", "bright": "brighter", "soft": "softer", "punchy": "punchier",
           "quiet": "quieter", "loud": "louder"}


def tag_vectors(data):
    """The model's vector for each tag, kept on disk because loading the model is slow."""
    path = os.path.join(data, "tag_vectors.json")
    try:
        with open(path) as f: saved = json.load(f)
        if saved["tags"] == TAGS: return np.array(saved["vectors"], np.float32)
    except (OSError, ValueError, KeyError):
        pass
    from msclap_backend import embed_text
    vectors = embed_text([f"this is a {t} song" for t in TAGS])
    with open(path, "w") as f: json.dump(dict(tags=TAGS, vectors=vectors.tolist()), f)
    return np.asarray(vectors, np.float32)


def shared_tags(song_vec, pool, row, tags, names=TAGS, n=3, at_least=85):
    """Descriptions the model links to both songs more strongly than to most of the pool.

    Percentiles matter here: raw scores favor broad words like "pop" for every song.
    """
    scores = np.asarray(pool, np.float32) @ np.asarray(tags, np.float32).T
    mine = np.asarray(song_vec, np.float32) @ np.asarray(tags, np.float32).T
    both = [min(percentile(scores[:, j], mine[j]), percentile(scores[:, j], scores[row, j]))
            for j in range(len(names))]
    order = np.argsort(both)[::-1][:n]
    return [names[j] for j in order if both[j] >= at_least]

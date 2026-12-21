"""Enrich each culture with sourced heritage fields.

Fields: tribe/ethnic group & subgroups, language & dialects, folk
traditions/folklore, festivals, clothing, food, music & dance,
religion/beliefs, art & sculpture, notable sites.

Sources (attributed per field in enrichment.json and in the app):
- English Wikipedia full article extracts, CC BY-SA 4.0: field text is
  extracted verbatim (sentences) from the most relevant article section,
  or keyword-matched sentences when no matching section exists.
- Wikidata (CC0): structured labels for languages spoken (P1412),
  religion (P140), country (P17), indigenous to (P2341) where present.

Nothing is invented: a field with no matching source text is recorded
as null and shown in the app as "Not stated in the sourced article".
Run: python3 fetch_enrichment.py   (writes enrichment.json)
"""
import json, re, urllib.parse, urllib.request

UA = {"User-Agent": "AfricaCulturalHeritageExplorer/2.0 (educational; Paul Akinpelu)"}

# display name -> Wikipedia article (38 pan-African from fetch_sources.py
# plus the 5 original Nigerian cultures, enriched from Wikipedia while
# their corpus text remains Paul's deposited dataset)
ARTICLES = {
    "Bini": "Edo people", "Hausa-Fulani": "Hausa-Fulani",
    "Igbo": "Igbo people", "Ijaw": "Ijaw people", "Yoruba": "Yoruba people",
    "Amazigh (Berber)": "Berbers", "Tuareg": "Tuareg people",
    "Coptic": "Copts", "Nubian": "Nubians", "Akan": "Akan people",
    "Ewe": "Ewe people", "Wolof": "Wolof people", "Bambara": "Bambara people",
    "Mossi": "Mossi people", "Songhai": "Songhai people", "Fon": "Fon people",
    "Mandinka": "Mandinka people", "Dogon": "Dogon people",
    "Amhara": "Amhara people", "Oromo": "Oromo people", "Somali": "Somalis",
    "Afar": "Afar people", "Maasai": "Maasai people",
    "Kikuyu": "Kikuyu people", "Luo": "Luo people", "Swahili": "Swahili people",
    "Baganda": "Ganda people", "Banyarwanda": "Banyarwanda",
    "Dinka": "Dinka people", "Malagasy": "Malagasy people",
    "Luba": "Luba people", "Kongo": "Kongo people",
    "Bamileke": "Bamileke people", "Fang": "Fang people",
    "Bemba": "Bemba people", "Shona": "Shona people", "Zulu": "Zulu people",
    "Xhosa": "Xhosa people", "Sotho": "Sotho people",
    "Tswana": "Tswana people", "Herero": "Herero people",
    "San": "San people", "Chewa": "Chewa people",
}

# field -> (section-heading keywords, sentence keywords)
FIELDS = {
    "tribe_ethnic_group": (["subgroup", "clan", "identity", "definition",
                            "ethnic", "groups", "people", "society"],
                           ["ethnic group", "subgroup", "clan", "tribe",
                            "sub-groups", "related groups"]),
    "language_dialects": (["language", "dialect", "linguistic"],
                          ["dialect", "language", "spoken", "speakers",
                           "mother tongue"]),
    "folk_traditions": (["folklore", "mythology", "oral", "tradition",
                         "custom", "culture", "society and culture"],
                        ["folklore", "oral tradition", "proverb", "myth",
                         "legend", "storytelling", "folktale", "griot"]),
    "festivals": (["festival", "celebration", "ceremon", "ritual"],
                  ["festival", "celebrat", "annual ceremony", "feast day"]),
    "clothing": (["clothing", "fashion", "dress", "attire", "costume"],
                 ["clothing", "garment", "worn", "dress", "cloth", "attire",
                  "headdress", "veil", "robe"]),
    "food": (["food", "cuisine", "diet", "culinary"],
             ["cuisine", "food", "dish", "staple", "eat", "meal", "diet"]),
    "music_dance": (["music", "dance", "performing arts", "arts"],
                    ["music", "dance", "drum", "song", "instrument",
                     "dancing"]),
    "religion_beliefs": (["religion", "belief", "spiritual", "worship"],
                         ["religion", "religious", "belief", "worship",
                          "spiritual", "ancestors", "deity", "deities",
                          "islam", "christian", "muslim"]),
    "art_sculpture": (["art", "sculpture", "architecture", "craft"],
                      ["sculpture", "bronze", "carving", "mask", "artwork",
                       "craft", "statue", "pottery", "weaving"]),
    "notable_sites": (["geography", "homeland", "settlement", "architecture",
                       "heritage", "sites", "kingdom", "capital"],
                      ["capital", "kingdom", "heritage site", "ruins",
                       "ancient city", "palace", "sacred site", "monument"]),
}
SKIP_SECTIONS = ("references", "see also", "external links", "notes",
                 "further reading", "bibliography", "notable", "sources")


def get_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA),
                                timeout=60) as r:
        return json.load(r)


def fetch_article(title):
    params = urllib.parse.urlencode({
        "action": "query", "prop": "extracts|pageprops",
        "explaintext": "1", "redirects": "1", "titles": title,
        "format": "json"})
    data = get_json("https://en.wikipedia.org/w/api.php?" + params)
    page = next(iter(data["query"]["pages"].values()))
    return (page.get("title", title), page.get("extract") or "",
            (page.get("pageprops") or {}).get("wikibase_item"))


def sections(extract):
    """[(heading, text)] including the lead as ('Introduction', ...)."""
    out, head, buf = [], "Introduction", []
    for line in extract.splitlines():
        m = re.match(r"^(={2,6})\s*(.+?)\s*\1\s*$", line.strip())
        if m:
            out.append((head, " ".join(buf)))
            head, buf = m.group(2).strip(), []
        elif line.strip():
            buf.append(line.strip())
    out.append((head, " ".join(buf)))
    return [(h, re.sub(r"\[\d+\]", "", t).strip()) for h, t in out
            if t.strip() and not any(s in h.lower() for s in SKIP_SECTIONS)]


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", text)
            if 40 <= len(s.strip()) <= 420]


def extract_field(secs, head_kw, sent_kw):
    """Best sourced excerpt: matching section first, else scored sentences."""
    for head, text in secs:
        if head == "Introduction":
            continue
        if any(k in head.lower() for k in head_kw):
            sents = sentences(text)
            # prefer sentences that also hit a field keyword
            scored = sorted(sents, key=lambda s: -sum(
                k in s.lower() for k in sent_kw))
            picked = [s for s in scored
                      if any(k in s.lower() for k in sent_kw)][:2]
            # A broadly-named section (e.g. "Culture") with no field
            # keyword sentence is not evidence for this field: keep
            # searching rather than quoting its opening sentences.
            # A specifically-named section ("Festivals", "Cuisine"...)
            # is evidence even if its sentences avoid the keyword.
            strong = ("festival", "cuisine", "food", "clothing", "fashion",
                      "music", "dance", "language", "dialect", "religion",
                      "folklore", "mythology", "sculpture", "clan",
                      "subgroup", "dress")
            if not picked and any(k in head.lower() for k in strong):
                picked = sents[:2]
            if picked:
                return {"text": " ".join(picked), "section": head}
    scored = []
    for head, text in secs:
        for s in sentences(text):
            score = sum(k in s.lower() for k in sent_kw)
            if score:
                scored.append((score, head, s))
    if not scored:
        return None
    scored.sort(key=lambda x: -x[0])
    top = scored[:2]
    return {"text": " ".join(s for _, _, s in top),
            "section": top[0][1]}


def wikidata_labels(qids):
    """Resolve QIDs to English labels in batches (Wikidata, CC0)."""
    labels = {}
    qids = [q for q in dict.fromkeys(qids) if q]
    for i in range(0, len(qids), 50):
        batch = qids[i:i + 50]
        params = urllib.parse.urlencode({
            "action": "wbgetentities", "ids": "|".join(batch),
            "props": "labels", "languages": "en", "format": "json"})
        data = get_json("https://www.wikidata.org/w/api.php?" + params)
        for qid, ent in data.get("entities", {}).items():
            lab = (ent.get("labels") or {}).get("en", {}).get("value")
            if lab:
                labels[qid] = lab
    return labels


def wikidata_claims(qid):
    if not qid:
        return {}
    data = get_json(f"https://www.wikidata.org/wiki/Special:EntityData/{qid}.json")
    ent = data["entities"][qid]
    wanted = {"P1412": "languages_spoken", "P140": "religion",
              "P17": "country", "P2341": "indigenous_to",
              "P361": "part_of", "P172": "ethnic_group"}
    out, need = {}, []
    for prop, key in wanted.items():
        vals = []
        for claim in (ent.get("claims") or {}).get(prop, []):
            try:
                vals.append(claim["mainsnak"]["datavalue"]["value"]["id"])
            except (KeyError, TypeError):
                pass
        if vals:
            out[key] = vals
            need += vals
    labels = wikidata_labels(need)
    return {k: sorted({labels[v] for v in vs if v in labels})
            for k, vs in out.items()}


def main():
    enrichment, coverage = {}, {f: 0 for f in FIELDS}
    for name, title in ARTICLES.items():
        try:
            real_title, extract, qid = fetch_article(title)
        except Exception as e:  # keep going; report honestly
            print("FAILED", name, e)
            continue
        secs = sections(extract)
        url = ("https://en.wikipedia.org/wiki/"
               + urllib.parse.quote(real_title.replace(" ", "_")))
        fields = {}
        for field, (head_kw, sent_kw) in FIELDS.items():
            got = extract_field(secs, head_kw, sent_kw)
            if got:
                coverage[field] += 1
                anchor = urllib.parse.quote(got["section"].replace(" ", "_"))
                fields[field] = {**got, "source_url": f"{url}#{anchor}",
                                 "source_title": real_title,
                                 "source": "English Wikipedia",
                                 "licence": "CC BY-SA 4.0"}
            else:
                fields[field] = None
        try:
            wd = wikidata_claims(qid)
        except Exception as e:
            print("Wikidata failed", name, e)
            wd = {}
        enrichment[name] = {
            "article": real_title, "article_url": url, "wikidata": qid,
            "wikidata_url": (f"https://www.wikidata.org/wiki/{qid}"
                             if qid else None),
            "wikidata_licence": "CC0",
            "structured": wd, "fields": fields,
        }
        have = sum(1 for v in fields.values() if v)
        print(f"OK {name}: {have}/{len(FIELDS)} fields, "
              f"structured={ {k: len(v) for k, v in wd.items()} }")
    json.dump(enrichment, open("enrichment.json", "w"),
              indent=1, ensure_ascii=False)
    print("TOTAL cultures", len(enrichment))
    print("Field coverage (of", len(enrichment), "):", coverage)


if __name__ == "__main__":
    main()

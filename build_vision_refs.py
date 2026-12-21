#!/usr/bin/env python3
"""Build sculpture-references.json for the computer-vision module.

Reference images are curated Wikimedia Commons files (exact titles below).
Metadata (licence, artist/credit, thumbnail, file page) is fetched live from
the Commons API so attribution in the app matches each file's own record.
No image is copied into this repo; the app hotlinks Commons thumbnails
(upload.wikimedia.org / thumb.wikimedia.org serve CORS headers), and every
reference card in the UI shows its licence + credit + link to the file page.

Run:  python3 build_vision_refs.py
"""
import html
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
API = "https://commons.wikimedia.org/w/api.php"

# culture, region, short style description (also used for text-embedding match),
# [exact Commons file titles]
REFERENCES = [
    ("Benin (Edo)", "West Africa",
     "Cast brass/bronze commemorative heads and plaques of the Benin Kingdom, coral-bead regalia, scarification marks.",
     ["Benin bronze Louvre A97-14-1.jpg", "Benin Bronzes.jpg"]),
    ("Yoruba (Ife)", "West Africa",
     "Naturalistic terracotta and brass heads from Ile-Ife, fine facial striations, serene realism.",
     ["Cabeza de rey (ciudad yoruba).jpg",
      "Arte yoruba, nigeria, testa da ife, 12-15mo secolo.JPG"]),
    ("Igbo-Ukwu", "West Africa",
     "Ninth-century cast bronze vessels and staff heads with intricate surface ornament, rope and insect motifs.",
     ["Bronze ornamental staff head, 9th century, Igbo-Ukwu.JPG",
      "Bronze pot, 9th century, Igbo-Ukwu, Nigeria.jpg"]),
    ("Nok", "West Africa",
     "Ancient terracotta heads and figures, triangular or D-shaped eyes, elaborate hairstyles, open mouths.",
     ["SCULPTURE OF NOK CULTURE NIGERIA.jpg",
      "Personaje femenino, Cultura Nok.jpg"]),
    ("Akan", "West Africa",
     "Small cast-brass goldweights (abrammudie), geometric and figurative proverb forms, gold-dust weighing.",
     ["Akan Goldweights.jpg", "Akan Gold Weight MHNT bovid head.jpg"]),
    ("Asante (Ashanti)", "West Africa",
     "Carved wooden stools (dwa) with crescent seat and geometric support, symbol of soul and authority.",
     ["Stool-Asante (British Museum).jpg",
      "Asante 'mmarima dwa' stool (Ghana), World Museum Liverpool.JPG"]),
    ("Bamana (Bambara)", "West Africa",
     "Chiwara antelope headdress crest sculptures, stylised roan antelope with openwork mane, agricultural rites.",
     ["Chiwara figure, Bambara people, Mali, 01.jpg",
      "Chiwara Mask in the National Ethnographic Museum, Warsaw.jpg"]),
    ("Dogon", "West Africa",
     "Weathered wooden ancestor figures with raised arms, elongated bodies, cliff dwellings of Bandiagara.",
     ["Tellem-Dogon figure (British Museum).jpg",
      "Figure rituelle Dogon (Mali).jpg"]),
    ("Dan", "West Africa",
     "Polished dark-wood masks with oval faces, slit eyes, smooth patina, Poro society.",
     ["Poro Society mask, Dan people, Honolulu Museum of Art, 4295.1.JPG",
      "Ritual mask, Dan people, Ivory Coast, 02.jpg"]),
    ("Senufo", "West Africa",
     "Carved wooden ancestor and bird (setien) figures, elongated forms, Poro society sculpture.",
     ["Figure, Senufo - Glenbow Museum - DSC00237.JPG",
      "Bird figure, Senufo - Glenbow Museum - DSC00299.JPG"]),
    ("Baoule", "West Africa",
     "Refined carved wooden spirit figures with scarification, elaborate coiffures, glossy patina.",
     ["Figure cultuelle baoulé-Côte d'Ivoire.jpg"]),
    ("Mende", "West Africa",
     "Black helmet masks (sowei) for Sande society, ringed neck folds, elaborate hairstyles.",
     ["Mende helmet mask (Sierra Leone), World Museum, Liverpool.JPG",
      "WLA ima Mende People helmet mask for Sande association.jpg"]),
    ("Baga", "West Africa",
     "Tall serpent headdress (a-ndëf / bansonyi) sculptures, undulating carved wooden snake forms.",
     ["A-ndëf (late 19th century) Baga people 2012.358 DP-41022-003 Front.jpg"]),
    ("Tuareg", "North Africa / Sahara",
     "Silver Agadez cross pendants and engraved jewellery, geometric Saharan metalwork.",
     ["Croix d'Agadez.jpg",
      "Brooklyn Museum 1998.12.5 Pendant Cross of In Gall.jpg"]),
    ("Ancient Egyptian", "North Africa",
     "Stone statues of pharaohs and gods, nemes headdress, hieroglyphs, formal frontal pose.",
     ["Predynastic statue of Min (Egyptian Museum, Cairo).JPG",
      "Statue Egyptian Museum.jpg"]),
    ("Nubian (Kushite)", "North Africa / Nile Valley",
     "Granite statues of Kushite kings such as Taharqa, ram of Amun, Nubian cap crown.",
     ["Granite ram of Amun with King Taharqa - British Museum.jpg",
      "Head of a statue of the king Taharqa - 25th Dynasty - Nubian Museum.jpg"]),
    ("Ethiopian", "East Africa",
     "Intricate openwork metal processional crosses, interlaced geometric lattice, Ethiopian Orthodox church art.",
     ["Ethiopian - Processional Cross - Walters 542894 - Side A.jpg",
      "Ethiopian Processional Crosses.jpg"]),
    ("Kongo", "Central Africa",
     "Nkisi power figures studded with nails and blades, mirrored medicine containers, minkisi.",
     ["Brooklyn Museum 1989.51.19 Figure of Standing Male Nkisi (3).jpg",
      "A nail effigy, Congo, West Africa. Wellcome M0002724.jpg"]),
    ("Luba", "Central Africa",
     "Carved wooden female figures, caryatid stools and bowls, scarification, glossy dark patina.",
     ["Figure for cult - Luba - Royal Museum for Central Africa - DSC06154.JPG",
      "Luba bowl with female figure (Bode-Museum).jpg"]),
    ("Kuba", "Central Africa",
     "Helmet masks (bwoom/moshambwooy) with geometric beadwork, cowries and raffia, Kuba kingdom regalia.",
     ["Brooklyn Museum 73.178 Bwoom Mask.jpg",
      "Brooklyn Museum 82.160 Mask.jpg"]),
    ("Chokwe", "Central Africa",
     "Pwo female ancestor masks with scarification patterns, fibre hair, naturalistic features.",
     ["Chokwe pwo mask in the Museu Afro Brasil, São Paulo.jpg",
      "Chihongo mask - Chokwe - DRC - Royal Palace, Brussels.JPG"]),
    ("Fang", "Central Africa",
     "Byeri reliquary guardian figures, muscular stylised wooden ancestors, polished patina.",
     ["Ancestor statue, reliquary guardian. Fang, Okak. Metropolitan Museum of Art.jpg",
      "1617 6077a Byeri reliquary figure, Fang, Gabon (5633950272).jpg"]),
    ("Makonde", "East / Southern Africa",
     "Dark ebony wood carvings, ujamaa family-tree sculptures of interlocking figures, mapiko masks.",
     ["Makonde carving 1.jpg", "Makonde carving 2.jpg"]),
    ("Shona / Great Zimbabwe", "Southern Africa",
     "Soapstone Zimbabwe Bird carvings from Great Zimbabwe, stylised bird on a column.",
     ["Zim-bird.jpg"]),
    ("Zulu", "Southern Africa",
     "Carved wooden headrests (isigqiki) and staffs with geometric amasumpa patterns.",
     ["Zulu headrest (British Museum).jpg",
      "Brooklyn Museum X968 Staff with Female Figure Udlwedlwe (3).jpg"]),
]


def clean(value):
    if not value:
        return ""
    text = re.sub(r"<[^>]+>", " ", value)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def fetch(titles):
    params = {
        "action": "query", "format": "json",
        "titles": "|".join("File:" + t for t in titles),
        "prop": "imageinfo",
        "iiprop": "url|size|extmetadata",
        "iiurlwidth": 400,
    }
    req = urllib.request.Request(
        API + "?" + urllib.parse.urlencode(params),
        headers={"User-Agent": "AfricaHeritageApp/1.0 (research; github Paulakinpelu)"})
    with urllib.request.urlopen(req, timeout=40) as resp:
        return json.load(resp)


def main():
    flat = [(culture, region, desc, title)
            for culture, region, desc, titles in REFERENCES for title in titles]
    by_title = {}
    for i in range(0, len(flat), 20):
        batch = [t for *_x, t in flat[i:i + 20]]
        data = fetch(batch)
        for page in (data.get("query") or {}).get("pages", {}).values():
            title = page["title"].removeprefix("File:")
            info = (page.get("imageinfo") or [None])[0]
            by_title[title] = info
            # Commons may normalise underscores/case; also index normalised form
            by_title[title.replace("_", " ")] = info
        time.sleep(1.5)

    out, missing = [], []
    for culture, region, desc, title in flat:
        info = by_title.get(title) or by_title.get(title.replace("_", " "))
        if not info:
            missing.append(title)
            continue
        em = info.get("extmetadata") or {}
        thumb = (info.get("thumburl") or info.get("url") or "").split("?")[0]
        out.append({
            "culture": culture,
            "region": region,
            "description": desc,
            "title": title,
            "image": thumb,
            "file_page": info.get("descriptionurl")
                or "https://commons.wikimedia.org/wiki/File:"
                + urllib.parse.quote(title.replace(" ", "_")),
            "licence": clean((em.get("LicenseShortName") or {}).get("value")),
            "credit": clean((em.get("Artist") or {}).get("value"))
                or clean((em.get("Credit") or {}).get("value")),
            "width": info.get("width"),
            "height": info.get("height"),
        })

    payload = {
        "generated_by": "build_vision_refs.py",
        "source": "Wikimedia Commons (per-image licence/credit below)",
        "note": ("Reference images for visual-similarity exploration only. "
                 "Similarity is not provenance or authentication."),
        "cultures": sorted({r["culture"] for r in out}),
        "references": out,
    }
    (HERE / "sculpture-references.json").write_text(
        json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"references: {len(out)} across {len(payload['cultures'])} cultures")
    for r in out:
        print(f" - {r['culture']}: {r['title'][:70]} | {r['licence']} | {r['credit'][:50]}")
    if missing:
        print("MISSING (not written):", *missing, sep="\n  ")


if __name__ == "__main__":
    main()

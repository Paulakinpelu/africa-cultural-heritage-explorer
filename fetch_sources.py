"""Fetch introductory extracts for African cultures from English Wikipedia.

Source licence: Wikipedia text is CC BY-SA 4.0. Each entry in sources.json
keeps its article title, URL and licence for attribution in the app.
Run: python3 fetch_sources.py
"""
import json, urllib.parse, urllib.request

# (display name, Wikipedia article title, region, countries/homeland note)
CULTURES = [
    # North Africa
    ("Amazigh (Berber)", "Berbers", "North Africa", "Morocco, Algeria, Tunisia, Libya, Mali, Niger"),
    ("Tuareg", "Tuareg people", "North Africa", "Sahara: Mali, Niger, Algeria, Libya, Burkina Faso"),
    ("Coptic", "Copts", "North Africa", "Egypt"),
    ("Nubian", "Nubians", "North Africa", "Southern Egypt and northern Sudan (Nile valley)"),
    # West Africa (beyond the original Nigerian corpus)
    ("Akan", "Akan people", "West Africa", "Ghana and Côte d'Ivoire"),
    ("Ewe", "Ewe people", "West Africa", "Ghana, Togo and Benin"),
    ("Wolof", "Wolof people", "West Africa", "Senegal and The Gambia"),
    ("Bambara", "Bambara people", "West Africa", "Mali"),
    ("Mossi", "Mossi people", "West Africa", "Burkina Faso"),
    ("Songhai", "Songhai people", "West Africa", "Mali, Niger and Nigeria (Niger River)"),
    ("Fon", "Fon people", "West Africa", "Benin and Togo"),
    ("Mandinka", "Mandinka people", "West Africa", "Mali, Guinea, Senegal, The Gambia, Sierra Leone"),
    ("Dogon", "Dogon people", "West Africa", "Mali (Bandiagara Escarpment)"),
    # East Africa / Horn
    ("Amhara", "Amhara people", "East Africa", "Ethiopia"),
    ("Oromo", "Oromo people", "East Africa", "Ethiopia and Kenya"),
    ("Somali", "Somalis", "East Africa", "Somalia, Ethiopia, Kenya, Djibouti"),
    ("Afar", "Afar people", "East Africa", "Ethiopia, Eritrea and Djibouti"),
    ("Maasai", "Maasai people", "East Africa", "Kenya and Tanzania"),
    ("Kikuyu", "Kikuyu people", "East Africa", "Kenya (Central Highlands)"),
    ("Luo", "Luo people", "East Africa", "Kenya and Tanzania (Lake Victoria)"),
    ("Swahili", "Swahili people", "East Africa", "Kenya, Tanzania, Mozambique coast and islands"),
    ("Baganda", "Ganda people", "East Africa", "Uganda (Buganda)"),
    ("Banyarwanda", "Banyarwanda", "East Africa", "Rwanda, Burundi, Uganda, DR Congo"),
    ("Dinka", "Dinka people", "East Africa", "South Sudan"),
    ("Malagasy", "Malagasy people", "East Africa", "Madagascar"),
    # Central Africa
    ("Luba", "Luba people", "Central Africa", "DR Congo"),
    ("Kongo", "Kongo people", "Central Africa", "DR Congo, Republic of Congo, Angola"),
    ("Bamileke", "Bamileke people", "Central Africa", "Cameroon"),
    ("Fang", "Fang people", "Central Africa", "Gabon, Equatorial Guinea, Cameroon"),
    ("Bemba", "Bemba people", "Central Africa", "Zambia and DR Congo"),
    # Southern Africa
    ("Shona", "Shona people", "Southern Africa", "Zimbabwe and Mozambique"),
    ("Zulu", "Zulu people", "Southern Africa", "South Africa (KwaZulu-Natal)"),
    ("Xhosa", "Xhosa people", "Southern Africa", "South Africa (Eastern/Western Cape)"),
    ("Sotho", "Sotho people", "Southern Africa", "Lesotho and South Africa"),
    ("Tswana", "Tswana people", "Southern Africa", "Botswana and South Africa"),
    ("Herero", "Herero people", "Southern Africa", "Namibia, Botswana, Angola"),
    ("San", "San people", "Southern Africa", "Botswana, Namibia, South Africa"),
    ("Chewa", "Chewa people", "Southern Africa", "Malawi, Zambia, Mozambique, Zimbabwe"),
]

def fetch(title):
    params = urllib.parse.urlencode({
        "action": "query", "prop": "extracts", "explaintext": "1",
        "redirects": "1", "titles": title, "format": "json",
    })
    req = urllib.request.Request(
        "https://en.wikipedia.org/w/api.php?" + params,
        headers={"User-Agent": "AfricaCulturalHeritageExplorer/2.0 (educational; Paul Akinpelu)"})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.load(r)
    pages = data["query"]["pages"]
    page = next(iter(pages.values()))
    text = (page.get("extract") or "").strip()
    # Drop section-heading lines and reference-heavy tail; cap at ~900 words
    # so every culture is represented at comparable depth.
    lines = [ln for ln in text.splitlines()
             if ln.strip() and not ln.strip().startswith("==")]
    text = " ".join(" ".join(lines).split()[:900])
    return page.get("title", title), text

out = []
for name, title, region, homeland in CULTURES:
    try:
        real_title, text = fetch(title)
    except Exception as e:
        print("FAILED", name, e); continue
    if len(text.split()) < 40:
        print("TOO SHORT, skipped", name, len(text.split())); continue
    url = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(real_title.replace(" ", "_"))
    out.append({
        "name": name, "region": region, "homeland": homeland, "text": text,
        "source_title": real_title, "source_url": url,
        "source": "English Wikipedia", "licence": "CC BY-SA 4.0",
    })
    print("OK", name, len(text.split()), "words", url)

json.dump(out, open("sources.json", "w"), indent=1, ensure_ascii=False)
print("TOTAL", len(out))

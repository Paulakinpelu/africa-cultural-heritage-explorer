# Africa Cultural Heritage Explorer

Working web app exploring **43 African cultures** across North (4), West (14),
East (12), Central (5) and Southern (8) Africa — not limited to Nigeria.

- Original Nigerian corpus: Bini, Hausa-Fulani, Igbo, Ijaw, Yoruba, from Paul
  Akinpelu's deposited dataset (DOI 10.5281/zenodo.24664669, CC BY 4.0).
- Pan-African corpus: 38 further cultures (Amazigh, Tuareg, Coptic, Nubian,
  Akan, Ewe, Wolof, Bambara, Mossi, Songhai, Fon, Mandinka, Dogon, Amhara,
  Oromo, Somali, Afar, Maasai, Kikuyu, Luo, Swahili, Baganda, Banyarwanda,
  Dinka, Malagasy, Luba, Kongo, Bamileke, Fang, Bemba, Shona, Zulu, Xhosa,
  Sotho, Tswana, Herero, San, Chewa) sourced from English Wikipedia article
  extracts, **CC BY-SA 4.0**, attributed per entry in the app and in
  `sources.json`. Re-fetch with `python3 fetch_sources.py`.

Each culture is enriched with sourced heritage fields — tribe/ethnic
group and subgroups, language and dialects, folk traditions/folklore,
festivals, clothing, food, music and dance, religion/beliefs, art and
sculpture styles, and notable sites/kingdoms — quoted verbatim from the
culture's English Wikipedia article (CC BY-SA 4.0, section linked per
field in the app) plus structured Wikidata labels (CC0: languages
spoken, religion, country, indigenous to) where present. Coverage of
43 cultures: tribe/language/religion 43, food 40, notable sites 38,
clothing 37, music/dance 36, folk traditions 33, art/sculpture 32,
festivals 27. A field the sourced article does not cover is shown as
"Not stated in the sourced article" — never filled in. Re-fetch with
`python3 fetch_enrichment.py` (writes `enrichment.json`, merged into
`data.json` by `build_data.py`; the ML corpus text is unchanged).
Search covers all enrichment fields, a dropdown filters to cultures
with sourced information on a chosen field, and visualisations include
field-coverage bars, coverage-by-region heat strips, and Wikidata
religion/language counts.

Machine learning (computed at build time in `build_data.py`): TF-IDF keywords,
NMF topic modelling (k=8), TF-IDF cosine similarity (closest pairs + heatmap),
nearest-culture text classifier, search and region filtering, deep-learning/computer-vision sculpture matching from multiple pictures and/or video frames extracted and averaged in-browser (`sculpture.html`), facial detection for privacy (`face-detection.js`: BlazeFace locates faces in pictures/video frames, boxes/crops shown, faces blurred by default before matching — detection only, no identification of individuals and no ethnicity/culture inference from faces; culture is matched from sculpture/clothing/objects/context), and visualisations (`visualizations.js`): region donut/bars, schematic region overview, word-frequency chart, keyword cloud, stacked topic distribution by region, similarity network, culture-comparison radar/bars, and sculpture reference/match-score charts — all computed from the corpus/reference data, labelled, no invented metrics. LDA/BERTopic
are methods named in the original Nigeria study/repository. **No coherence or
accuracy metrics are claimed**; similarity reflects shared vocabulary in the
source texts. Culture/region/homeland labels are simplified for exploration.

Run: `python3 build_data.py && python3 -m http.server 8000` then open
http://localhost:8000 (requires numpy for the build step only; the app itself
is static HTML/JS + `data.json`).

Dataset DOI: https://doi.org/10.5281/zenodo.24664669 |
Manuscript DOI: https://doi.org/10.5281/zenodo.24963699
Original code: https://github.com/Paulakinpelu/Nigeria-Cultural-Heritage-Topic-Modelling-using-BERTopic-LDA |
ORCID 0009-0007-4489-5642 | MIT (code); corpus texts under their stated licences.

Live app (once GitHub Pages is enabled):
https://paulakinpelu.github.io/africa-cultural-heritage-explorer/

## Share it — hashtags for global reach

Both pages carry share buttons (LinkedIn, X, Facebook, Threads, WhatsApp,
Telegram, email, copy link/hashtags) built from the live page URL, plus
Open Graph/Twitter/keywords meta tags. Core hashtags:

#AfricanHeritage #DigitalHumanities #MachineLearning #ComputerVision
#CulturalHeritage #OpenScience #AfricanStudies #HeritageTech
#AfricanArt #AfricanSculpture #TopicModelling #NLP #DeepLearning
#MuseumTech #GLAM #AfricanCulture #AfricanDiaspora #DataVisualisation

Use a platform-appropriate subset (LinkedIn 5–8, X 2–4, Instagram 15–20
in the first comment, Facebook 3–5, Threads/Mastodon/Bluesky 3–6) and
rotate regional sets (West/East/North/Central/Southern Africa) between
posts rather than stacking them all. Full per-platform post drafts,
hashtag bank and launch sequence: `SHARING-PACK.md` (not deployed).
Post only after the live URL above is verified working; no Sponsors link.

GitHub repo topics: african-heritage, cultural-heritage, africa,
digital-humanities, topic-modelling, nlp, machine-learning,
computer-vision, deep-learning, tensorflowjs, data-visualisation,
open-data, museum, sculpture, heritage.

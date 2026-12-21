# Africa Cultural Heritage Explorer

Working web app exploring **43 African cultures** across North (4), West (14),
East (12), Central (5) and Southern (8) Africa — not limited to Nigeria.

- Original Nigerian corpus: Bini, Hausa-Fulani, Igbo, Ijaw, Yoruba, from Paul
  Akinpelu's deposited data set (Akinpelu, 2026a; CC BY 4.0).
- Pan-African corpus: 38 further cultures (Amazigh, Tuareg, Coptic, Nubian,
  Akan, Ewe, Wolof, Bambara, Mossi, Songhai, Fon, Mandinka, Dogon, Amhara,
  Oromo, Somali, Afar, Maasai, Kikuyu, Luo, Swahili, Baganda, Banyarwanda,
  Dinka, Malagasy, Luba, Kongo, Bamileke, Fang, Bemba, Shona, Zulu, Xhosa,
  Sotho, Tswana, Herero, San, Chewa) sourced from English Wikipedia article
  extracts (Wikipedia contributors, n.d.), **CC BY-SA 4.0**, attributed per entry in the app and in
  `sources.json`. Re-fetch with `python3 fetch_sources.py`.

Each culture is enriched with sourced heritage fields — tribe/ethnic
group and subgroups, language and dialects, folk traditions/folklore,
festivals, clothing, food, music and dance, religion/beliefs, art and
sculpture styles, and notable sites/kingdoms — quoted verbatim from the
culture's English Wikipedia article (CC BY-SA 4.0, section linked per
field in the app) plus structured Wikidata labels (Wikidata contributors, n.d.; CC0: languages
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
NMF topic modelling (k=8; Lee & Seung, 1999), TF-IDF cosine similarity (closest pairs + heatmap),
nearest-culture text classifier, search and region filtering, deep-learning/computer-vision sculpture matching (MobileNetV2, Sandler et al., 2018;
TensorFlow.js, Smilkov et al., 2019; Universal Sentence Encoder, Cer et al., 2018) from multiple pictures and/or video frames extracted and averaged in-browser (`sculpture.html`; reference embeddings precomputed offline by `build_reference_embeddings.mjs` into `sculpture-embeddings.json`, so the browser embeds only the visitor's own pictures/frames — models lazy-loaded, uploads downscaled, progress/timeout/cancel on Identify), facial detection for privacy (`face-detection.js`: BlazeFace, Bazarevsky et al., 2019, locates faces in pictures/video frames, boxes/crops shown, faces blurred by default before matching — detection only, no identification of individuals and no ethnicity/culture inference from faces; culture is matched from sculpture/clothing/objects/context), and visualisations (`visualizations.js`): region donut/bars, schematic region overview, word-frequency chart, keyword cloud, stacked topic distribution by region, similarity network, culture-comparison radar/bars, and sculpture reference/match-score charts — all computed from the corpus/reference data, labelled, no invented metrics. LDA (Blei et al., 2003) and BERTopic (Grootendorst, 2022)
are methods named in the original Nigeria study (Akinpelu, 2026b)/repository. **No coherence or
accuracy metrics are claimed**; similarity reflects shared vocabulary in the
source texts. Culture/region/homeland labels are simplified for exploration.

Run: `python3 build_data.py && python3 -m http.server 8000` then open
http://localhost:8000 (requires numpy for the build step only; the app itself
is static HTML/JS + `data.json`).

Original code: https://github.com/Paulakinpelu/Nigeria-Cultural-Heritage-Topic-Modelling-using-BERTopic-LDA |
ORCID 0009-0007-4489-5642 | MIT (code); corpus texts under their stated licences.

Live app (once GitHub Pages is enabled):
https://paulakinpelu.github.io/africa-cultural-heritage-explorer/

## References (APA 7th edition)

Full reference list, per-entry citation formats and in-text forms:
`REFERENCES.md`. The app renders the same list with hanging indents.

Akinpelu, P. (2026a). *Nigeria Cultural Heritage Datasets* [Data set].
Zenodo. https://doi.org/10.5281/zenodo.24664669

Akinpelu, P. (2026b). *Nigeria's cultural heritage using topic
modelling* [Preprint]. Zenodo. https://doi.org/10.5281/zenodo.24963699

Bazarevsky, V., Kartynnik, Y., Vakunov, A., Raveendran, K., &
Grundmann, M. (2019). *BlazeFace: Sub-millisecond neural face
detection on mobile GPUs* [Preprint]. arXiv.
https://doi.org/10.48550/arXiv.1907.05047

Blei, D. M., Ng, A. Y., & Jordan, M. I. (2003). Latent Dirichlet
allocation. *Journal of Machine Learning Research, 3*, 993–1022.
https://www.jmlr.org/papers/v3/blei03a.html

Cer, D., Yang, Y., Kong, S.-y., Hua, N., Limtiaco, N., St. John, R.,
Constant, N., Guajardo-Céspedes, M., Yuan, S., Tar, C., Sung, Y.-H.,
Strope, B., & Kurzweil, R. (2018). *Universal sentence encoder*
[Preprint]. arXiv. https://doi.org/10.48550/arXiv.1803.11175

Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L.
(2009). ImageNet: A large-scale hierarchical image database. In
*2009 IEEE Conference on Computer Vision and Pattern Recognition*
(pp. 248–255). IEEE. https://doi.org/10.1109/CVPR.2009.5206848

Grootendorst, M. (2022). *BERTopic: Neural topic modeling with a
class-based TF-IDF procedure* [Preprint]. arXiv.
https://doi.org/10.48550/arXiv.2203.05794

Lee, D. D., & Seung, H. S. (1999). Learning the parts of objects by
non-negative matrix factorization. *Nature, 401*(6755), 788–791.
https://doi.org/10.1038/44565

Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018).
MobileNetV2: Inverted residuals and linear bottlenecks. In *2018
IEEE/CVF Conference on Computer Vision and Pattern Recognition*
(pp. 4510–4520). IEEE. https://doi.org/10.1109/CVPR.2018.00474

Smilkov, D., Thorat, N., Assogba, Y., Yuan, A., Kreeger, N., Yu, P.,
Zhang, K., Cai, S., Nielsen, E., Soergel, D., Bileschi, S., Terry, M.,
Nicholson, C., Gupta, S. N., Sirajuddin, S., Sculley, D., Monga, R.,
Corrado, G., Viégas, F. B., & Wattenberg, M. (2019). TensorFlow.js:
Machine learning for the web and beyond. *Proceedings of Machine
Learning and Systems, 1*, 309–321.
https://proceedings.mlsys.org/paper_files/paper/2019/hash/acd593d2db87a799a8d3da5a860c028e-Abstract.html

TensorFlow. (n.d.). *TensorFlow.js* (Version 4.22.0) [Computer
software]. Retrieved December 21, 2026, from
https://www.tensorflow.org/js

TensorFlow Models. (n.d.-a). *BlazeFace* (Version 0.0.7) [Computer
software]. Retrieved December 21, 2026, from
https://www.npmjs.com/package/@tensorflow-models/blazeface

TensorFlow Models. (n.d.-b). *MobileNet* (Version 2.1.1) [Computer
software]. Retrieved December 21, 2026, from
https://www.npmjs.com/package/@tensorflow-models/mobilenet

TensorFlow Models. (n.d.-c). *Universal Sentence Encoder* (Version
1.3.3) [Computer software]. Retrieved December 21, 2026, from
https://www.npmjs.com/package/@tensorflow-models/universal-sentence-encoder

Wikidata contributors. (n.d.). *Wikidata*. Retrieved December 21,
2026, from https://www.wikidata.org

Wikimedia Commons contributors. (n.d.). *Wikimedia Commons*.
Retrieved December 21, 2026, from https://commons.wikimedia.org

Wikipedia contributors. (n.d.). *Wikipedia*. Retrieved December 21,
2026, from https://en.wikipedia.org

Per-entry Wikipedia/Wikidata/Wikimedia Commons references are
generated in APA 7 format in the app (see `REFERENCES.md`).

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

## ♥ Support

[![♥ Support](https://img.shields.io/badge/%E2%99%A5_Support-Paulakinpelu-ea4aaa?style=for-the-badge&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/Paulakinpelu)

If this project helps you, please consider sponsoring @Paulakinpelu on GitHub Sponsors.

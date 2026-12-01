# SOURCES.md — durable archives, provenance, licenses, checksums

Stored in `archives/` (outside any scratchpad). Re-verified this session by downloading from Zenodo and comparing to the record.

| File | Source | Size (B) | MD5 (Zenodo record = downloaded) | SHA-256 (computed here) |
|---|---|---|---|---|
| `archives/data.zip` | https://zenodo.org/api/records/6345323/files/data.zip/content | 685,139,353 | 5a1d93c6616c5fdac31547f00ed372e8 ✔ | e691e9b85d4eb4ad5c2c32b76c6830852a17763b32dbc7d82ae93222e709367f |
| `archives/code.zip` | https://zenodo.org/api/records/6345323/files/code.zip/content | 158,613 | 803b9befb83aa3fd8e30d6e9200b6079 ✔ | cf64652dc0cee84003f32c925fd9e7b141dfb163a35c8e3911ef7df1a5f6979b |
| `archives/zenodo_record_6345323.json` | https://zenodo.org/api/records/6345323 (metadata as fetched 2026-11-23) | 4,586 | – | – |

- Record: DOI 10.5281/zenodo.6345323, published 2022-03-10, title "Data for 'GAN-Aimbots: The Next Generation of Cheating in Multiplayer Video Games'".
- **Data license:** CC-BY-4.0 (Zenodo record metadata). Attribution to Kanervisto, Kinnunen, Hautamäki is required for any redistribution/derived release.
- **Code license:** MIT (GitHub `Miffyli/gan-aimbots`, license API = MIT; HEAD commit `30aad15c8fcba81a606103afce1668eb2b8b8302`, 2022-05-13). The Zenodo `code.zip` was compared by checksum only; I did not diff it against the GitHub HEAD this session.
- Paper: arXiv 2205.07060 (read earlier); IEEE Trans. Games DOI 10.1109/TG.2022.3173450 (not read).
- `extracted/` holds the unzipped archives (contains raw `hwid`s in JSON and file names): **local only, never publish**. `private/` holds the pseudonymisation salt and per-episode outcomes: **local only**.
- Extraction was into its own directory; scripts live elsewhere; no archive content was executed.

## Repository note (2026-12-01)
`archives/code.zip` was committed in the first commit and has been untracked since. It contains the authors' aimbot parameters and Windows mouse-emulation code and no license file (MIT is declared in the GitHub repository), so it is not redistributed here: obtain it from the Zenodo link above and verify the checksum. The first commit still contains it; history was not rewritten.

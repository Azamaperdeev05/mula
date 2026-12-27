# What comes next for mula

How the model got here is in [`docs/HISTORY.md`](docs/HISTORY.md).

1. **Digitize the archive.** 3,259 kuis, 11,647 pages. **Batch 1 complete** (`omr_pipeline/digitize_archive.py`): **62 kuis across 62 distinct books (150 pages, 5,692 bars, 54,685 notes)** digitized end-to-end with `mula v0.3.0` + `П`/`V` bowing (2,897 marks) + Viterbi tablature + MIDI at **92.02% valid-meter bars** (11 Gold 100%, 35 Silver 90%+, 16 Review, 0 failed), harvesting **824 leak-free gold staves** and **224 fixable broken-meter hard staves** for `v0.4.0`. Resume Batch 2+ anytime (`digitize_archive.py` skips completed IDs automatically).
2. **Handwriting.** `mula` reads 9 of 29 handwritten bars. It needs bars corrected by hand; so far 108 were usable.
3. **A better test.** The 31 locked staves lack 23 printed grace notes and one staff has wrong triplets. A musician should
   confirm the corrected copy in `benchmarks/gold_corrected/` and the 100 new bars. Aday and Sarzhaylau still need full
   transcriptions, and 5 to 7 more test kuis from other books would help.
4. ~~**Symbols it has hardly seen:**~~ **Improved in `v0.3.0`** — Note Atlas v3 (`+1,200` targeted rare-rhythm / dense-kui / multi-clef staves) + sequence-level Musical-Reward GRPO cut `symbol_atlas` error **22.58% -> 17.84%**, `clefs_atlas` **12.73% -> 10.62%**, heavy Soviet scans **17.04% -> 12.49%**, and lifted 16 unseen real books past **91.26%** valid-meter bars (**668/732**). Crossed noteheads and even rarer ornaments can be expanded further later.
5. ~~**Strumming marks.**~~ **Done in `v0.2.0`** — exact barline + notehead-X DP alignment, fermata/beam/Cyrillic-text rejection, and multi-style topological `П` / `V` classification (**37.9% -> 100.0%** exact note-level F1 across real Kazakh books, 0/26 false positives).
6. ~~**Tablature.**~~ **Done in `v0.2.0`** — global Viterbi DP minimum-hand-movement tablature with open-string hand persistence, stretch-free voicings, and ergonomic `quart`/`quint` auto-detection (**-56%** large shifts on *Qosalqa*, **-20.6%** hand movement on *Zhaylau*).

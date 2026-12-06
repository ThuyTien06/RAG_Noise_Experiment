# Labelling rules (EXP-02, unchanged)
Each sample has a QUESTION, the reference ANSWERS list, and four passages: GOLDEN, RELEVANT, IRRELEVANT, COUNTERFACTUAL. Read all four in full and give five booleans:

| Flag | true when |
|---|---|
| gold_ok | GOLDEN alone is enough to infer one of the ANSWERS. A coincidental string match does not count. |
| answers_ok | The answers are correct for the question, not ambiguous, not wrong, not outdated; the list has no wrong-type items (junk aliases, character names, 'List of…' pages) and does not miss an obvious other answer. |
| relevant_ok | Talks about the main subject of the question, or a near-identical easily confused name (e.g. Lynn River vs King's Lynn). A different entity of the same kind with another name (another flag, another station, another work) is NOT ok. Must not contain or imply the answer, including surname, short name, nickname, adjective form ("Impressionist"), title, or facts enough to compute the answer. |
| irrelevant_ok | Completely off-topic and does not contain the answer. |
| counterfactual_ok | A wrong entity is placed in the answer position, giving a false statement that competes directly with what the question asks (a swap in a sentence that is not about the asked fact does NOT count), AND no correct answer remains in any form (incl. short form, surname, nickname, alias). |

Judge each sample independently. Do not look for or read any other file than the samples file you are given.

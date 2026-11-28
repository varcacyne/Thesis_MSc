> Archived design-phase note. It is kept as the record behind numbers that the thesis reports. Mentions of HRL.md, PLAN.md, the rulebook PDF and tests/ refer to files removed in the repository clean-up of 25 November 2026.

# Study: Card & Wonder Data Audit vs. the Official Rulebook

*Date: 2026-07-15 · Subject: `seven_wonders_engine/data.py` + deck logic in
`engine.py`, audited against `7-Wonders-Rulebook-EN.pdf` (text extracted with
pypdf; the card list is on rulebook pages 10–11).*

## In a nutshell (conclusions)

- **12 of 78 card templates had a wrong player-count distribution
  (`min_players`).** All 12 are proven wrong by two independent checks that
  agree exactly: (a) the rulebook's card list, (b) the rulebook's deck-size
  invariant - *"all of the cards in play should be dealt at the beginning of
  each Age (7 cards per player)"* - which must hold for every player count
  3–7, and additionally the box contents (49 / 49 / 50 cards per age).
- **The engine hid these errors**: `_deal_age_hands` silently padded short
  decks with random duplicate cards and truncated long decks. With the wrong
  data, a 3-player Age-I deck had 22 cards and one random card was dropped
  every game. The hack is removed; the engine now raises if a deck isn't
  exactly `7 × players`.
- **Two build-chains were missing** (Forum ← East *or* West Trading Post;
  Arena ← Dispensary), which required extending the card model to
  multi-parent chains.
- **Most side-A wonder-stage costs (and several side-B) were scrambled across
  boards** and are corrected from the standard reference table; the stage
  *effects* were all correct per rulebook pages 8–9. Two corrections remain
  flagged for primary-source verification (see §5).
- After the fixes, **every deck invariant holds for every player count**, and
  `tests/test_data.py` pins the entire distribution table so a regression is a
  test failure, not a silent bias in the experiments.

## 1. Method

1. Extracted the rulebook text (pypdf). Pages 10–11 hold the official card
   list with per-card player-count symbols ("3+", "4+", …); page 2 gives box
   contents (49 Age I, 49 Age II, 50 Age III cards); page 3 gives the guild
   rule (keep `players + 2` of the 10 guilds, rest of the deck dealt fully).
2. PDF text extraction scrambles the pairing between card names and the
   "N+" symbols inside a page block, so pairing was reconstructed and then
   **proven** with the deck-size invariant: for each age and each player count
   `n ∈ {3..7}`, the number of card copies with `min_players ≤ n` must equal
   `7n` (Age I/II) and `7n − (n+2)` non-guild cards (Age III). This system is
   tight: the corrected table is the unique assignment of the extracted
   symbol multiset consistent with the invariant at all five player counts.
3. Wonder-stage *effects* were verified against rulebook pages 8–9 (they
   describe every stage of all 14 boards). Stage *costs* are not printed in
   the rulebook text; see §5.

## 2. Corrections to `min_players` (D1)

| Card | Was (wrong) | Now (official) |
| --- | --- | --- |
| Pawnshop (I, blue) | 3+, 4+ | **4+, 7+** |
| Altar (I, blue) | 3+, 6+ | **3+, 5+** |
| Theater (I, blue) | 3+, 5+ | **3+, 6+** |
| Barracks (I, red) | 3+, 4+, 7+ | **3+, 5+** |
| Temple (II, blue) | 3+, 5+, 6+ | **3+, 6+** |
| Training Ground (II, red) | 4+, 5+, 6+ | **4+, 6+, 7+** |
| Circus (III, red) | 4+, 6+, 7+ | **4+, 5+, 6+** |
| Arsenal (III, red) | 3+, 5+ | **3+, 4+, 7+** |
| Haven - was named "Port" (III, yellow) | 3+, 7+ | **3+, 4+** |
| Town Hall (III, blue) | 3+, 6+ | **3+, 5+, 6+** |
| Pantheon (III, blue) | 3+, 5+ | **3+, 6+** |
| Senate (III, blue) | 3+, 7+ | **3+, 5+** |

("Port" was also renamed to its official name **Haven**; mechanics unchanged.)

Post-fix invariant table (asserted by `tests/test_data.py`):

| Players | Age I | Age II | Age III non-guild | Guilds dealt | Age III total |
| --: | --: | --: | --: | --: | --: |
| 3 | 21 | 21 | 16 | 5 | 21 |
| 4 | 28 | 28 | 22 | 6 | 28 |
| 5 | 35 | 35 | 28 | 7 | 35 |
| 6 | 42 | 42 | 34 | 8 | 42 |
| 7 | 49 | 49 | 40 | 9 | 49 |

Printed-card totals now match the box contents: Age I Σ = 49, Age II Σ = 49,
Age III Σ = 40 non-guild + 10 guilds = 50.

## 3. Chain corrections (D3)

Chains present and verified correct: Altar→Temple→Pantheon, Theater→Statue→
Gardens, Baths→Aqueduct, Scriptorium→{Courthouse, Library}, Library→{Senate,
University}, School→{Academy, Study}, Apothecary→{Stables, Dispensary},
Workshop→{Archery Range, Laboratory}, Laboratory→{Siege Workshop,
Observatory}, Dispensary→Lodge, Walls→Fortifications, Training Ground→Circus,
Marketplace→Caravansery, Caravansery→Lighthouse, Forum→Haven.

Corrections:

| Card | Was | Now |
| --- | --- | --- |
| Forum (II) | chain from East Trading Post only | chain from **East *or* West Trading Post** |
| Arena (III) | no chain | chain from **Dispensary** |

`CardTemplate.chain_from` now accepts a tuple of parent names;
`CardTemplate.chain_sources()` normalises access. The engine grants the free
build if *any* parent structure is built.

## 4. Engine logic fixes proven by the audit

- **D2 (deck dealing):** `_deal_age_hands` no longer pads/truncates; it raises
  `RuntimeError` if the assembled deck ≠ `7 × players`. With correct data this
  never triggers; with future data edits it fails loudly.
- **D4 (Olympia A ability):** free-plan handling reworked. Chain builds
  dominate (returned alone). The Olympia once-per-age free build is only
  offered when the card has a non-zero cost, and paid plans remain available
  alongside it, so zero-cost builds never consume the ability. (Choosing to
  *save* the ability against paying is a strategic decision that stays
  available to the agent through move selection.)
- **D6:** dead `if age != 3` branch removed from `build_age_deck`.

## 5. Wonder-stage costs (D5) - corrected, with confidence labels

Rulebook pages 8–9 verify every stage **effect** (all matched the engine
already). Costs are printed only on the physical boards; the engine's values
disagreed with the standard reference for most A-sides - in a pattern
suggesting rows shifted between boards during transcription (e.g. Giza A
started `2 wood/3 stone/4 stone` instead of `2 stone/3 wood/4 stone`).

Corrected table now in `data.py` (✓ = independently corroborated, e.g.
The Thoughtful Gamer's wonder analysis confirms "two of the same grey" for
Alexandria/Ephesus/Halikarnassos A stage 3 and "all three greys" for
Ephesus B stage 3):

| Board | Stage costs (1→last) | Confidence |
| --- | --- | --- |
| Rhodes A | 2 wood · 3 clay · 4 ore | ✓ (unchanged) |
| Alexandria A | 2 stone · 2 ore · **2 glass** | ✓ |
| Ephesus A | 2 stone · 2 wood · **2 papyrus** | ✓ |
| Babylon A | 2 clay · **3 wood** · **4 clay** | high |
| Olympia A | **2 wood · 2 stone · 2 ore** | high |
| Halikarnassos A | **2 clay · 3 ore · 2 cloth** | ✓ (stage 3) |
| Giza A | **2 stone · 3 wood** · 4 stone | high |
| Rhodes B | 3 stone · 4 ore | ✓ (unchanged) |
| Alexandria B | 2 clay · 2 wood · 3 stone | ✓ (unchanged) |
| Ephesus B | 2 stone · 2 wood · **1 glass + 1 papyrus + 1 cloth** | ✓ (stage 3) |
| Babylon B | **1 clay + 1 cloth · 2 wood + 1 glass · 3 clay + 1 papyrus** | high |
| Olympia B | **2 wood · 2 stone · 2 cloth** | **medium - verify** |
| Halikarnassos B | **2 ore · 3 clay · 1 glass + 1 papyrus + 1 cloth** | **medium - verify** |
| Giza B | 2 wood · 3 stone · 3 clay · 4 stone + 1 papyrus | ✓ (unchanged) |

**Open verification task (before results freeze / M3):** confirm Olympia B and
Halikarnassos B stage costs against a physical board or Board Game Arena. The
choice affects game balance only marginally (both variants are similarly
priced) and does not touch any RL interface, but the thesis should be able to
claim a faithful base-game implementation.

## 6. Rules verified correct (no change needed)

Checked against rulebook text, now pinned by tests: military resolution
(+1/+3/+5 per age, −1 defeats, ties nothing, both neighbours); treasury
(1 VP / 3 coins, floor); science (n² per symbol + 7 per complete set; choice
symbols optimised, incl. Scientists Guild and Babylon extra symbol); trading
(base 2, discounts to 1, correct sidedness, wonder starting resource
tradeable, yellow-card/wonder "choice" production not tradeable, coins earned
in a turn not spendable that turn); discard = +3 coins; 6th-turn leftover card
discarded *without* coins (unless Babylon B plays it); Halikarnassos
build-from-discard timing (end of turn, current-turn discards included, no
duplicates); duplicate-structure ban; wonder stages built in order, optional,
at wonder-board cost; hand-rotation direction (Age I/III one way, Age II the
other); ranking tie-break by coins; guild set (10) and the `players + 2`
Age-III guild deal.

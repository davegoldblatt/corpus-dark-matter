# We haven't found the lost city of Purušhaddum.

Purušhaddum is a documented Old Assyrian trading town in Bronze Age Anatolia. We have no field identification and cannot exclude the western inland proposal or the Acemhöyük area. **Specialist review is pending.**

[Read the case file](CASE-FILE.md) · **[Play The Lost Cities Challenge](https://davegoldblatt.github.io/corpus-dark-matter/)** · [Four-page illustrated brief](Purushaddum.pdf) · [Reproduce the analysis](REPRODUCE.md)

**The Lost Cities Challenge** · Fifteen reference towns take turns hiding. Place them closer than our formula can. [Download the project](https://github.com/davegoldblatt/corpus-dark-matter/archive/refs/heads/main.zip), unzip it and open `docs/index.html` in a browser to play offline.

An Old Assyrian letter describes four messengers taking two roads toward one town. Could those roads help locate Purušhaddum? Even if each party passed through the town its road was named for, **92.44% of the tested land area still fits both routes**.

The strongest apparent result depends on a single trading partner. With Šalatuwar in the terrain model, the western region gets 98.15% of the score weight. Remove it and that falls to 2.65%. Neither figure is a probability of finding the town. We seek Assyriologists and independent evidence of dated, completed journey legs or matched travel times. Please send no site coordinates.

![Terrain improves eight of fifteen fixed-anchor tests. Omitting Šalatuwar shifts the score from west to central Anatolia.](figures/recovery.svg)

## A check against places we know

We reproduced the two historical median errors from [Barjamovic and colleagues (2019)](https://doi.org/10.1093/qje/qjz009), then hid each of 15 reference locations in turn. In the fresh joint refit, the trade model missed by a median **124.93 km**. A traffic-weighted average of visible partners missed by **78.51 km**.

Adding terrain to the separate joint grid model helped six towns, hurt six and left three unchanged. Its median paired gain was **zero**. The nominal 90% regions missed every held-out town. The [per-town results](results/hidden-towns.csv) show why comparing two headline medians alone can mislead.

## Try the test

With Python 3.10 or later, run these from the repository root. No downloads or API calls are needed for these checks.

```sh
python3 check_results.py
python3 check_results.py --days 7 8
python3 -B text-audit/verify.py
```

The second command tests a hypothetical seven travel days from Kaneš to Purušhaddum against eight from Kaneš to Ḫattuš. Only the central window survives both sets of assumptions. Try 13, 23 or 45 in place of 7. No qualifying pair of measured journeys was found. The five days mentioned in [Ka 410](https://oare.byu.edu/epigraphies/236ee90d-67c9-4881-a334-14466c73d9c2) appear to be an expectation, with the departure point unknown.

## Explore the evidence

- [Case file and sources](CASE-FILE.md) explains the two roads, the market-choice letter and the proposed test for new evidence.
- [Reproduction guide](REPRODUCE.md) covers the original [Harvard archive](https://doi.org/10.7910/DVN/P81WBZ), numerical methods and optional inputs. [Aggregate results](aggregate.json) record the reference run.
- [Text audit](text-audit/) checks how masking place names affected classification on 140 selected passages. Its aggregate counts let readers recompute the scores. Reassessing individual readings requires the original sources.
- [Alternative counting rules](results/counting.csv) and [travel-time ratios](results/travel-ratios.csv) show which assumptions change the conclusion.

This is an AI-assisted research case file, dated 12 December 2026. It identifies no archaeological site. Source archives, raw passages and precise candidate locations are excluded.

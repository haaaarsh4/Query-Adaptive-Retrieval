# Query-adaptive retrieval on MS MARCO: is it worth leaving SPLADE?

A short study of when it is worth sending a query to a different retrieval system.

SPLADE++ ED turned out to be the strongest single system here, so the interesting question is not which system is best. It is whether any per-query information exists that justifies leaving SPLADE for a different system, and whether the detour pays for the compute it costs. I ran four systems over the same 8.8 million passages, measured what each one costs, audited the judgments the comparison rests on, and then tested the idea properly instead of building a router on top of a number that looked good.

## Credit

Nearly everything in here stands on work by **Dr. Jimmy Lin** and the group he leads at the University of Waterloo. This is a short study, and it is very much inspired by the way his group works: measure the cost, check the labels, and publish the regression numbers so someone else can repeat you.

- [Anserini](https://github.com/castorini/anserini) is his group's Lucene toolkit for reproducible IR research. Every ranking in this repository came out of it, through the command line, unchanged.
- [Pyserini](https://github.com/castorini/pyserini) is the Python side of that project, and it is what I actually typed. The prebuilt MS MARCO indexes are the ones his group hosts, `trec_eval` reached me through Anserini's fatjar, and the published 2CR regression tables were the reference I checked all four reproductions against.

Without those three things this study would have been several weeks of index building followed by worse measurements than the ones here. The tools did not just save time, they made the numbers trustworthy enough to argue with.

To be clear about what this is and is not: it is an independent student study. It was not done with Dr. Lin or his group, and they have not seen it. Any mistakes are entirely mine.

## The question

SPLADE++ EnsembleDistil was the strongest single system here, so the question isn't "which system is best?" It is whether any per-query information justifies leaving SPLADE for BM25 or a dense retriever, and whether the detour saves enough compute to matter.

I ran four systems over the same 8.8 million passages, measured what each one costs, checked the judgments the comparison depends on, and tested the idea before building anything.

## What the measurements say


| System | dev MRR@10 | DL19 nDCG@10 | DL20 nDCG@10 |
|---|---|---|---|
| BM25 (k1 0.9, b 0.4) | 0.1840 | 0.5058 | 0.4796 |
| SPLADE++ EnsembleDistil | 0.3828 | 0.7308 | 0.7197 |
| Dense TCT-ColBERT-v2-HN+ | 0.3584 | 0.7204 | 0.6882 |
| BM25 + dense, alpha 0.06 | 0.3683 | 0.7320 | 0.7016 |

SPLADE beats the published hybrid on dev and on DL20 and loses DL19 by 0.0012, which is why always-SPLADE is the baseline to beat here, not the hybrid.

**The ceiling is real in arithmetic and fragile in the labels.** A perfect chooser over the three core systems would reach 0.4856 MRR@10 on dev against 0.3827 for always-SPLADE. That is +0.1030, or 26.9%, and it is the number that makes adaptive routing look worth building. It does not survive better labels. On DL19 and DL20, where the judgments are dense, the same three systems buy 2.8% and 3.7%. Thinning those two collections down to dev's density of one relevant passage per query pushes their relative gains up to 102% and 57%. So sparse labels alone are enough to produce a gain as large as the dev number.

**Cost does not rescue it either.** Sent one query at a time, the perfect router costs 2.3 times always-SPLADE, because about 18% of the queries are best served by dense. Batched, it is cost neutral at batch 64 and 5% more expensive at batch 16. The often quoted 8.7 times penalty for dense is partly a thread artefact: with threads held constant it is 3.7 times. One genuinely good result for routing is that ties are common (37.7% of dev queries tie exactly between BM25 and SPLADE), so sending tied queries to the cheapest tied system comes out 30% cheaper at large batches. It is just not a reason to build a router.

**There is no cheap signal to route on.** Fourteen features built from the query text and the BM25 score distribution reach a best discriminative AUC of 0.566, against a pre-registered bar of 0.65. A fair SPLADE-plus-dense hybrid, with its fusion weight chosen on five folds by cross-validation, gains 2.3% over SPLADE alone at 2.7 to 11.8 times the price.

## The two frontiers

The blue curve is what a router could earn if it knew in advance which system would win each query. The orange curve is what random routing earns. The distance between them is the whole argument.

![Cost and quality frontier on MS MARCO dev, two systems](figures/frontier_two_systems_msmarco-v1-passage.dev.png)

The upper curve is a ceiling, not a router. It goes flat once about 15% of queries go to BM25 and stays at 0.4270 out to 45%, which is a perfect router at 117 ms against 183 ms for always-SPLADE. So routing would be worth something if you could know in advance which system wins each query. The judgments are too sparse to say which system really wins, and the feature test found nothing cheap that predicts it.

![Three-system cost and quality frontier on MS MARCO dev](figures/frontier_three_systems_msmarco-v1-passage.dev.png)

Adding dense raises the ceiling and drags the price up with it. The point on the far right is dense at 1,599 ms serial, which is why every serial routing proposal in this study loses money.

## Running it

Everything is in one notebook.

```
query_adaptive_retrieval.ipynb
```

It has two modes. By default every analysis loads its stored measurement from `eval/` and prints it, which takes about a minute and needs no indexes. Set `RUN_HEAVY = True` and the notebook recomputes everything instead, which needs the 25 GB dense index, a JDK 21, and around four hours on 8 cores.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install jupyter
.venv/bin/jupyter lab query_adaptive_retrieval.ipynb
```

The measured environment used a CPU-only torch build (`--index-url https://download.pytorch.org/whl/cpu`). A CUDA build gives the same numbers and costs several gigabytes more. If a JDK is not already on `PATH`, put one at `~/.local/jdk21` or set `JAVA_HOME`.

## What is in the repository

```
query_adaptive_retrieval.ipynb   the whole study, in order, with the reasoning in prose
requirements.txt                 pinned to the versions the numbers came from
runs/    <system>.<collection>.txt   13 TREC runs at depth 1000
eval/    every measurement, one file per experiment, plus eval/m3a for the diagnostics
figures/ two frontiers per collection
```

There are no loose scripts. Each experiment is one function in one cell, and the cell above it explains what the function measures and why.

## House rules

The measurements used 8 of 64 available cores at `nice` 10, with the GPUs hidden and a CPU-only torch build. Judgments were never used to tune or select anything. The diagnostics registered their thresholds before the numbers existed, and one of them failed: the pre-registered cost check misses at batch 16 by a small margin, and `eval/m3a/e2_routed_cost.json` records it as a failure instead of rounding it away. If you quote the "cost neutral when batched" line, quote it with batch 64 attached.

If something here looks wrong, it probably is somewhere, and I would love to learn exactly where I went wrong.
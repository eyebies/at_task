QUESTION 3 — DEDUPLICATION AT SCALE
OVERALL DESIGN
I would build a distributed 1:N face deduplication service around the frozen InsightFace embedding model, using Milvus with 3 logical shards and a scatter-gather search architecture.
The key principle is that shards are search workers, not independent decision makers. Every shard participates in the search, results are gathered and globally ranked, and only then is the final duplicate decision made.

End-to-end flow:

New enrolment
→ InsightFace 512-D embedding
→ L2 normalization
→ Scatter query to all 3 Milvus shards
→ HNSW Top-K search on each shard
→ Gather and globally rank candidates
→ Exact cosine re-ranking
→ Threshold + Top-1/Top-2 margin
→ Approve / Duplicate / Manual Review

GALLERY SIZE AND SHARDING
Gallery size = 50M identities.
Assume a 512-dimensional FP32 embedding.

Embedding size:
512 dimensions × 4 bytes = 2,048 bytes ≈ 2 KB

Total raw vector storage:
50M × 2 KB = 100 GB

With 3 logical shards:

50M / 3 = 16.67M identities per shard

16.67M × 2 KB ≈ 33.3 GB raw vectors per shard

The actual memory requirement will be higher because HNSW requires graph/index memory, and Milvus requires additional memory for metadata, replicas and operational headroom.

Therefore, the production RAM requirement should be determined through benchmarking rather than using the 100 GB raw-vector figure alone.

Three shards are an initial capacity decision. I would increase the shard count if memory, throughput or index-build time becomes the bottleneck.

SCATTER-GATHER AND SHARD BOUNDARIES
The query is sent to all three shards in parallel.
Initial configuration:

Shard 1 → HNSW → Top 200
Shard 2 → HNSW → Top 200
Shard 3 → HNSW → Top 200

The coordinator then gathers:

3 × 200 = 600 candidates

These candidates are deduplicated by identity ID, globally ranked, and passed to the exact scoring stage.

This solves the shard-boundary problem because no shard makes an independent decision. A duplicate located in any of the three shards can participate in the global ranking.

However, scatter-gather does not remove the approximation risk of HNSW. If HNSW fails to return the true nearest identity from a shard, the gather layer cannot recover it.

Therefore, HNSW recall must continuously be measured against exhaustive exact search.

HNSW CONFIGURATION
I would initially benchmark the following configuration:
Metric: COSINE
M: approximately 32
efConstruction: approximately 300–400
efSearch: approximately 500–2,000
Top-K per shard: approximately 200

These are starting points and would be tuned using production-like benchmarks.

The most important search-quality metric is Recall@K against exhaustive exact search, especially Recall@1.

If recall is insufficient, I would first increase efSearch. If that is still insufficient, I would rebuild the index with stronger HNSW parameters or evaluate another index type.

THE "FULL GALLERY" CONSTRAINT
There is an important distinction between:
"Searching the entire gallery"

and

"Using an approximate index over the entire gallery."

HNSW searches the distributed gallery, but it does not mathematically guarantee that the nearest vector will be returned.

An exhaustive exact search requires:

50M × 512
= 25.6 billion dimension comparisons per query

Raw vector data involved:

50M × 512 × 4 bytes
= 100 GB per query

Therefore, if "checked against the full gallery" is a strict regulatory requirement, the authoritative approval path must be an exhaustive distributed exact search.

The exact architecture would be:

Query
→ Exact search on Shard 1
→ Exact search on Shard 2
→ Exact search on Shard 3
→ Gather local top results
→ Global exact result
→ Final decision

The three shards allow the exhaustive search to run in parallel.

My preferred architecture is therefore:

HNSW = fast candidate-generation path

Exact search = authoritative/reference path

If the business or regulator accepts a measured approximate-recall target, HNSW + exact candidate re-ranking can become the production decision path, while exhaustive exact search runs continuously on a sampled shadow workload.

EXACT RE-RANKING
For the approximate path:
3 shards × 200 candidates
= 600 candidates

Exact scoring requires:

600 × 512
= 307,200 dimension operations

Compared with a full exact search:

50M × 512
= 25.6 billion dimension operations

Therefore:

25.6 billion / 307,200
≈ 83,333×

The candidate exact stage requires approximately 83,000 times fewer dimension operations than comparing against the entire gallery.

The final decision should use both an absolute similarity threshold and the margin between the Top-1 and Top-2 candidates.

Decision logic:

High similarity + sufficient margin → likely duplicate

Low similarity → approve

Borderline similarity or margin → manual review

Thresholds must be calibrated using the actual production capture distribution rather than copied from a generic face-recognition benchmark.

STORAGE AND CONSISTENCY
The identity database is the source of truth. Milvus is the search-serving layer.
Each vector record should contain:

identity_id
embedding
model/preprocessing version
enrolment timestamp
gallery/version state
Writes must be durable and idempotent.
A newly approved identity must become searchable before another enrolment can bypass it. Therefore, the approval path requires a strong consistency strategy.

The gallery should also be versioned so that Milvus indexes can be rebuilt independently of the source-of-truth database.

MONITORING
I would monitor four categories.
A. SYSTEM HEALTH

p50/p95/p99 latency
QPS
queue depth
CPU and RAM utilization
shard imbalance
Milvus failures/timeouts
replication lag
index build/load time
B. SEARCH QUALITY
HNSW Recall@1
Recall@10
Recall@100
Recall@200
approximate-vs-exact Top-1 agreement
similarity-score distribution
Top-1/Top-2 margin distribution
C. DECISION QUALITY
duplicate/rejection rate
approval rate
manual-review rate
percentage of cases near threshold
confirmed duplicate rate
confirmed false-match rate
appeal/rework rate
D. DATA CORRECTNESS
Daily reconciliation should verify:

Source identities − Milvus identities = 0

Milvus identities − Source identities = 0

except for explicitly defined pending/deleted states.

I would also check for missing embeddings, incorrect dimensions, incorrect model versions, duplicate identity IDs and stale indexes.

The system should detect degradation before users complain. Early warning signals include falling HNSW recall, increasing borderline scores, increasing false-match adjudications, score-distribution drift, and increasing disagreement between HNSW and exact search.

ACCURACY WHEN GROUND TRUTH IS SCARCE
I would maintain a continuously refreshed adjudicated evaluation set containing:
confirmed same-person pairs
confirmed different-person pairs
hard look-alikes
representative production samples
Ground truth would come from confirmed duplicate investigations, manual-review outcomes, controlled repeat captures and sampled adjudication.
Random negative pairs are not sufficient because most are trivially different. I would continuously collect hard negatives: different people producing unusually high similarity scores.

The most important live accuracy test is to compare HNSW against exhaustive exact search on a sample of production queries.

For each sampled query:

HNSW result
versus
Exhaustive exact result

Then measure:

Top-1 agreement
Recall@K
score difference
whether the final duplicate/non-duplicate decision changes
This provides continuous measurement of approximate-search recall even when labelled ground truth is limited.
CHANGE AND REPLACEMENT POLICY
If HNSW recall falls below the agreed target:
Increase efSearch.
If necessary, rebuild with higher M/efConstruction.
If memory or latency becomes unacceptable, evaluate another index.
If latency becomes the problem:
Tune efSearch.
Increase query-node capacity or replicas.
Increase shard count if necessary.
Consider another index.
If memory becomes the problem:
Increase shard count.
Re-evaluate replication.
Consider a more memory-efficient index such as DiskANN.
I would initially reject IVF/DiskANN because HNSW provides a strong latency/recall trade-off for a 50M in-memory gallery.
I would switch when:

the gallery becomes too large to keep economically in RAM;
HNSW memory becomes the dominant infrastructure cost; or
the required latency/recall can no longer be achieved.
I would reject a single large shard because it creates a larger failure and rebuild domain and provides less parallelism.
I would increase the number of shards when memory, throughput or rebuild time requires it.

MIGRATION AND CHANGE COST
The embedding model is frozen, so changing it should be considered a major migration rather than routine tuning.
If the model eventually changes:

50M identities × inference cost per embedding
= full-gallery re-embedding cost

The entire Milvus index must then be rebuilt.

I would use versioned galleries:

gallery_v1
→ build gallery_v2 in parallel
→ re-embed/re-index
→ offline evaluation
→ shadow production traffic
→ compare v1 and v2
→ switch serving alias
→ retain v1 for rollback

This allows a new version to be validated without putting the live system at unnecessary risk.

Changing efSearch is relatively cheap because it does not require rebuilding the entire index.

Changing HNSW M or the embedding model is more expensive because it requires index rebuilding, additional capacity and a controlled migration.

FINAL DESIGN TRADE-OFF
The final production architecture is:
Frozen InsightFace
→ 512-D normalized embedding
→ 3-way scatter
→ HNSW search on all shards
→ global gather
→ exact cosine re-ranking
→ threshold + Top-1/Top-2 margin
→ decision

The key trade-offs are:

HNSW vs exhaustive exact search
HNSW provides practical latency but is approximate.
Exact search provides exhaustive correctness but requires approximately 25.6 billion dimension comparisons and 100 GB of raw vector reads per query.

Three shards vs one large shard
Three shards provide parallelism, smaller failure domains and easier scaling.
The trade-off is additional coordination and operational complexity.

HNSW vs IVF/DiskANN
HNSW is preferred initially for its latency/recall characteristics.
I would move to another index if memory cost or latency becomes unacceptable as the gallery grows.

Approximate production path vs exhaustive production path
If "full gallery" is a strict regulatory requirement, exhaustive distributed exact search remains authoritative.
If an empirically validated recall SLA is acceptable, HNSW + exact candidate re-ranking becomes the production path, with exhaustive search continuously used as a reference.

The most important architectural point is:

Scatter-gather solves the shard-boundary problem.

Exact re-ranking provides deterministic scoring for retrieved candidates.

Exhaustive shadow search measures the approximation risk.

At 50M identities, approximately 100 GB of raw vectors and 25.6 billion dimension comparisons per exhaustive query make exact search expensive. The proposed design therefore trades some infrastructure and operational complexity for high recall, horizontal scalability, measurable correctness and reversible upgrades.

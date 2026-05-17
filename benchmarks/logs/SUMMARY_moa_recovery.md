# MoA recovery — quantitative

432 drugs, 27 MoA classes (random kNN baseline = 0.037)

| Representation | dim | kNN-5 acc | KMeans ARI | KMeans NMI | Silhouette |
|---|---|---|---|---|---|
| Morgan_FP | 1024 | 0.310 | 0.024 | 0.376 | -0.043 |
| HG_pretrained | 256 | 0.618 | 0.192 | 0.554 | -0.014 |
| VeloPert_drug_embed | 128 | 0.368 | 0.080 | 0.415 | -0.061 |
| VeloPert_v0 | 256 | 0.364 | 0.088 | 0.421 | -0.040 |
| HG+v0 | 512 | 0.528 | 0.178 | 0.546 | -0.013 |

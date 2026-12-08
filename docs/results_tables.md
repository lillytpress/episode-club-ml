### Test set: model comparison

|  | RMSE ↓ | MAE ↓ | P@10 ↑ | R@10 ↑ | NDCG@10 ↑ | Hit@10 ↑ | Coverage |
|---|---|---|---|---|---|---|---|
| Global mean | 1.216 | 0.989 | 0.004 | 0.026 | 0.014 | 0.044 | 1.000 |
| Popularity | 1.045 | 0.812 | 0.030 | 0.202 | 0.108 | 0.270 | 0.266 |
| Item-kNN | 1.081 | 0.779 | 0.036 | 0.236 | 0.141 | 0.320 | 0.948 |
| SVD-MF | 1.039 | 0.804 | 0.024 | 0.148 | 0.088 | 0.219 | 0.583 |
| ClubRec, full (MLP + side features) | 1.108 | 0.807 | 0.038 | 0.254 | 0.146 | 0.339 | 0.983 |
| **ClubRec, selected (no_mlp_branch)** | 1.046 | 0.819 | **0.039** | **0.263** | **0.153** | **0.351** | 0.968 |
| ClubRec, rating-optimal (T1_d64_bpr0.5_l2.05) | **1.021** | **0.775** | 0.031 | 0.211 | 0.120 | 0.283 | 0.417 |

### Hyperparameter tuning (round 2, two-head; selected on val NDCG@10)

|  | dim | BPR w | L2 rating | L2 engage | lr | best epoch | val NDCG@10 | val RMSE |
|---|---|---|---|---|---|---|---|---|
| T1_d64_bpr0.5_l2.05 | 64 | 0.5 | 0.05 | 0.05 | 0.002 | 3 | 0.136 | **1.011** |
| T2_d64_bpr2_l2.05 | 64 | 2 | 0.05 | 0.05 | 0.002 | 7 | 0.142 | 1.020 |
| T3_d128_bpr2_l2r.2_l2e.005 | 128 | 2 | 0.2 | 0.005 | 0.002 | 17 | 0.174 | 1.098 |
| T4_d128_bpr2_l2r.5_l2e.005 | 128 | 2 | 0.5 | 0.005 | 0.002 | 17 | 0.173 | 1.095 |
| T5_d128_bpr2_l2r1_l2e.005 | 128 | 2 | 1 | 0.005 | 0.002 | 15 | 0.173 | 1.076 |
| T6_d128_bpr5_l2r.5_l2e.005 | 128 | 5 | 0.5 | 0.005 | 0.002 | 12 | **0.175** | 1.076 |
| T7_d128_bpr2_l2r.5_l2e.02 | 128 | 2 | 0.5 | 0.02 | 0.002 | 26 | 0.162 | 1.093 |
| T8_d64_bpr2_l2r.5_l2e.005 | 64 | 2 | 0.5 | 0.005 | 0.002 | 23 | 0.172 | 1.096 |

### Round 1 (v1 single-head) exploration

|  | best epoch | val NDCG@10 | val RMSE at best |
|---|---|---|---|
| A_small_d32 | 3 | 0.115 | 1.050 |
| B_base_d64 | 3 | 0.124 | 1.053 |
| C_large_d128 | 25 | 0.175 | 1.533 |
| D_wd_1e-2 | 3 | 0.125 | 1.053 |
| H_wd_1e-1 | 3 | 0.127 | 1.050 |
| E_no_dropout | 3 | 0.123 | 1.057 |
| F_low_lr | 25 | 0.118 | 1.245 |
| G_heavy_bpr | 3 | 0.151 | 1.122 |

### Ablation (test set; each row retrains the tuning winner T6 without one component)

|  | RMSE ↓ | NDCG@10 ↑ | R@10 ↑ | Hit@10 ↑ | Coverage | ΔNDCG vs full |
|---|---|---|---|---|---|---|
| full | 1.108 | 0.146 | 0.254 | 0.339 | 0.983 | 0.000 |
| no_engagement_head_mse_only | 1.048 | 0.065 | 0.143 | 0.206 | 0.124 | -0.081 |
| single_head_v1_bpr_on_ratings | 1.867 | 0.146 | 0.259 | 0.350 | 0.978 | 0.000 |
| no_mlp_branch | 1.046 | 0.153 | 0.263 | 0.351 | 0.968 | 0.006 |
| no_biases | 1.113 | 0.147 | 0.256 | 0.343 | 0.988 | 0.000 |
| no_side_features | 1.057 | 0.150 | 0.262 | 0.350 | 0.926 | 0.004 |
| no_l2_regularization | 1.054 | 0.145 | 0.252 | 0.337 | 0.868 | -0.001 |

### Clubs: group aggregation (400 random + 400 like-minded clubs, test set)

hit = share of members with ≥ 1 loved show in the club's top 10; misery = share of clubs whose top 10 has a show some member rated ≤ 2★.

|  | hit (like-minded) | hit (random) | ndcg (like-minded) | ndcg (random) | misery (like-minded) | misery (random) |
|---|---|---|---|---|---|---|
| ClubRec (personal lists) · individual | 0.269 | 0.270 | 0.120 | 0.111 | — | — |
| ClubRec · average | 0.199 | 0.188 | 0.084 | 0.078 | 0.048 | 0.068 |
| Popularity · average | 0.194 | 0.196 | 0.084 | 0.080 | 0.043 | 0.052 |
| ClubRec · borda | 0.191 | 0.190 | 0.080 | 0.076 | 0.048 | 0.065 |
| ClubRec · least misery | 0.166 | 0.171 | 0.069 | 0.068 | 0.045 | 0.068 |
| Item-kNN · average | 0.149 | 0.159 | 0.066 | 0.062 | 0.022 | 0.052 |
| Item-kNN · borda | 0.115 | 0.138 | 0.049 | 0.051 | 0.015 | 0.052 |
| Item-kNN · least misery | 0.106 | 0.120 | 0.041 | 0.048 | 0.020 | 0.043 |

### Claude Haiku 5.5 vs. ML recommenders (120 clubs, identical metrics)

|  | hit@10 ↑ | NDCG@10 ↑ | hit@3 ↑ | misery@10 ↓ | in catalog | valid picks | grounded reasons | $/club | latency s |
|---|---|---|---|---|---|---|---|---|---|
| Claude: hybrid | **0.234** | **0.091** | **0.105** | 0.033 | 1.000 | 10.000 | 0.983 | 0.002 | 9.994 |
| Popularity | 0.213 | 0.081 | 0.091 | 0.025 | 1.000 | 10.000 | — | 0.000 | — |
| Claude: catalog | 0.212 | 0.075 | 0.070 | 0.033 | 1.000 | 9.950 | 0.999 | 0.002 | 12.408 |
| ClubRec: average | 0.186 | 0.088 | 0.095 | 0.033 | 1.000 | 10.000 | — | 0.000 | — |
| ClubRec: least misery | 0.181 | 0.077 | 0.074 | 0.042 | 1.000 | 10.000 | — | 0.000 | — |
| Item-kNN: average | 0.164 | 0.069 | 0.080 | 0.017 | 1.000 | 10.000 | — | 0.000 | — |
| Claude: app | 0.108 | 0.048 | 0.071 | 0.008 | 0.495 | 4.942 | 1.000 | 0.003 | 18.127 |

Claude responses: 360, total cost $0.73 (summed from per-response usage stored in the cache).

### Paired significance (per-user NDCG@10, 35,442 test users; p = 0 means < 0.0002)

|  | ClubRec NDCG | baseline NDCG | rel. gain | p (paired bootstrap) | users ClubRec better | users baseline better |
|---|---|---|---|---|---|---|
| Item-kNN | 0.153 | 0.141 | 0.079 | 0.000 | 0.227 | 0.196 |
| Popularity | 0.153 | 0.108 | 0.416 | 0.000 | 0.250 | 0.157 |
| SVD-MF | 0.153 | 0.088 | 0.732 | 0.000 | 0.288 | 0.170 |

### Fold-in used by the web app (test set)

The fold-in uses each user's train+val ratings as history; the baselines marked "train+val history" get the same history for a fair comparison.

|  | rmse | ndcg@10 | recall@10 | hit@10 |
|---|---|---|---|---|
| ClubRec selected, trained embeddings (train-only history) | 1.046 | 0.153 | 0.263 | 0.351 |
| Fold-in (what the app runs) | 1.034 | 0.177 | 0.298 | 0.393 |
| Item-kNN (train+val history) | — | 0.155 | 0.257 | 0.348 |
| Popularity (train+val history) | — | 0.110 | 0.205 | 0.275 |

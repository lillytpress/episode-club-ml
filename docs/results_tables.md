### Hyperparameter tuning (round 2, two-head; selected on val NDCG@10)

|  | dim | BPR w | L2 rating | L2 engage | lr | best epoch | val NDCG@10 | val RMSE |
|---|---|---|---|---|---|---|---|---|
| T1_d64_bpr0.5_l2.05 | 64 | 0.5 | 0.05 | 0.05 | 0.002 | 3 | 0.136 | **1.011** |
| T2_d64_bpr2_l2.05 | 64 | 2 | 0.05 | 0.05 | 0.002 | 7 | **0.142** | 1.020 |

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

### Clubs: group aggregation (400 random + 400 like-minded clubs, test set)

hit = share of members with ≥ 1 loved show in the club's top 10; misery = share of clubs whose top 10 has a show some member rated ≤ 2★.

|  | hit (like-minded) | hit (random) | ndcg (like-minded) | ndcg (random) | misery (like-minded) | misery (random) |
|---|---|---|---|---|---|---|
| ClubRec · least misery | 0.239 | 0.171 | 0.106 | 0.068 | 0.050 | 0.000 |
| ClubRec · average | 0.223 | 0.176 | 0.109 | 0.068 | 0.050 | 0.000 |
| Popularity · average | 0.210 | 0.223 | 0.105 | 0.078 | 0.050 | 0.000 |
| ClubRec (personal lists) · individual | 0.206 | 0.173 | 0.095 | 0.068 | — | — |
| ClubRec · borda | 0.206 | 0.176 | 0.092 | 0.068 | 0.050 | 0.050 |
| Item-kNN · borda | 0.124 | 0.182 | 0.030 | 0.075 | 0.000 | 0.000 |
| Item-kNN · least misery | 0.117 | 0.201 | 0.027 | 0.093 | 0.000 | 0.000 |
| Item-kNN · average | 0.114 | 0.189 | 0.036 | 0.067 | 0.050 | 0.050 |

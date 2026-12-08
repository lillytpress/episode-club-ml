"""Generate notebooks/results_walkthrough.ipynb (then execute it with nbconvert).

    python notebooks/build_notebook.py && jupyter nbconvert --to notebook --execute --inplace notebooks/results_walkthrough.ipynb

AI attribution: written with Claude Code (Claude Opus 5.5). See ATTRIBUTION.md.
"""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

nb.cells = [
    md("# What should our club watch next? Results walkthrough\n\n"
       "ECE 386 final project. This notebook **loads saved results** from `results/` (no retraining) and "
       "shows every table and figure, then runs a live demo on one simulated club.\n\n"
       "Pipeline: `src/prepare_data.py` → `src/run_experiments.py` → `src/error_analysis.py` → "
       "`src/groups.py` → `src/foldin.py` → `src/claude_recs.py` → `src/make_figures.py`."),
    code("import json, sys\nfrom pathlib import Path\nimport pandas as pd\nfrom IPython.display import Image, display\n"
         "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
         "sys.path.insert(0, str(ROOT / 'src'))\nR, F = ROOT / 'results', ROOT / 'docs' / 'figures'\n"
         "j = lambda n: json.loads((R / n).read_text())\npd.set_option('display.precision', 4)"),
    md("## 1. Data: Netflix Prize, TV series only\nSeasons are collapsed into shows, then k-core filtered; "
       "the split is per-user temporal (latest 10% → test). See `docs/data_card.md`."),
    code("print(json.dumps(json.loads((ROOT / 'data/processed/summary.json').read_text()), indent=1))\n"
         "shows = pd.read_csv(ROOT / 'data/processed/shows.csv')\n"
         "shows.sort_values('n_ratings', ascending=False).head(10)[['show_name','year','n_titles','n_ratings','mean_rating']]"),
    md("## 2. Model comparison on the test set\nRating accuracy (RMSE, MAE) and top-10 ranking (Precision, Recall, "
       "NDCG, HitRate, catalog coverage). Relevant = held-out show rated ≥ 4★."),
    code("base, final = j('baselines.json'), j('final.json')\nsel = j('final_selected.json')\n"
         "rows = {k: v['test'] for k, v in base.items()}\nrows['ClubRec full'] = final['test']\n"
         "rows[f\"ClubRec selected ({sel['variant']})\"] = sel['test']\n"
         "sig = j('significance.json')\nrows['ClubRec rating-optimal'] = sig['rating_optimal_variant']['test']\n"
         "pd.DataFrame(rows).T.drop(columns='n_eval_users')"),
    md("**Is the gain over Item-kNN real?** Paired bootstrap over per-user NDCG@10 on the test set:"),
    code("pd.DataFrame(sig['paired_ndcg_tests_test_split']).T"),
    code("display(Image(F / 'model_comparison.png'))"),
    md("## 3. Hyperparameter tuning\n**Round 1 (v1, single head)** showed BPR on the rating output destroys calibration: "
       "ranking improves while val RMSE climbs above the global-mean baseline. Weight decay does not help."),
    code("v1 = j('tuning_v1_single_head.json')\n"
         "pd.DataFrame({k: {**{p: v['config'][p] for p in ['dim','dropout','lr','weight_decay','bpr_weight']},"
         " 'best_epoch': v['best_epoch'], 'val_ndcg@10': v['val_ndcg@10'], 'val_rmse': v['val_rmse']} for k, v in v1.items()}).T"),
    code("display(Image(F / 'tuning_v1_single_head.png'))"),
    md("**Round 2 (final two-head architecture):** rating head trained by MSE only; engagement head trained by BPR "
       "with the rating head detached; explicit L2 on embeddings. Selected on validation NDCG@10."),
    code("t = j('tuning.json')\n"
         "pd.DataFrame({k: {**{p: v['config'][p] for p in ['dim','bpr_weight','l2_emb','lr']},"
         " 'best_epoch': v['best_epoch'], 'val_ndcg@10': v['val_ndcg@10'], 'val_rmse': v['val_rmse']} for k, v in t.items()}).T"
         ".sort_values('val_ndcg@10', ascending=False)"),
    code("display(Image(F / 'tuning.png'))"),
    md("## 4. Training curves of the selected model"),
    md("After the ablation (section 5), the variant with the best **validation** NDCG (with a calibration guard on val RMSE) "
       "was retrained and deployed. Its curves:"),
    code("print('tuned config:', final['winner'], '| deployed variant:', sel['variant'])\nprint(sel['selection_rule'])\n"
         "print(json.dumps(sel['config'], indent=1))\ndisplay(Image(F / 'training_curves.png'))"),
    md("## 5. Ablation study\nEach row retrains the selected config with one component removed."),
    code("a = j('ablation.json')\npd.DataFrame({k: v['test'] for k, v in a.items()}).T"
         "[['rmse','mae','ndcg@10','recall@10','hit@10','coverage']]"),
    code("display(Image(F / 'ablation.png'))"),
    md("## 6. Error analysis"),
    code("e = j('error_analysis.json')\nfor key in ['by_user_activity','by_show_popularity','by_true_rating','hit10_by_user_activity']:\n"
         "    print(key); display(pd.DataFrame(e[key]))\nprint(json.dumps(e['popularity_bias'], indent=1))"),
    code("display(pd.DataFrame(e['worst_shows']))\ndisplay(pd.DataFrame(e['most_recommended']))\n"
         "for f in e['failure_cases'][:3]: print(json.dumps(f, indent=1))"),
    code("display(Image(F / 'error_analysis.png'))"),
    md("## 7. Clubs: group aggregation\n400 random + 400 like-minded clubs of 3–5 real users. "
       "**misery@10** = share of clubs whose top 10 contains a show some member rated ≤ 2★ in held-out data."),
    code("pd.DataFrame(j('groups.json')).sort_values(['kind','member_hit'], ascending=[True, False])"),
    code("display(Image(F / 'groups.png'))"),
    md("## 8. Claude Haiku 5.5 vs. ClubRec\nSame clubs, same metrics. Prompt designs: **app** (production prompt, "
       "free text), **catalog** (must pick from the 403 shows), **hybrid** (ClubRec proposes 30, Claude re-ranks + explains)."),
    code("c = j('claude_eval.json')\nprint('clubs:', c['n_clubs'], '| totals:', json.dumps(c['totals_all_responses']))\n"
         "pd.DataFrame(c['overall']).set_index('system').sort_values('member_hit', ascending=False)"),
    code("pd.DataFrame(c['by_kind']).pivot(index='system', columns='kind', values=['member_hit','misery'])"),
    code("display(Image(F / 'claude_comparison.png'))\nfor ex in c['examples'][:2]: print(json.dumps(ex, indent=1))"),
    md("## 9. Fold-in (what the web app runs)\nThe app can't retrain per club, so it fits each member's vector from "
       "their ratings with frozen show parameters (ridge regression, MLP branch dropped)."),
    code("fo = j('foldin.json')\nprint('lambda =', fo['lambda'])\n"
         "pd.DataFrame({'ClubRec deployed (full network)': sel['test'], 'Fold-in (app)': fo['test']}).T[['rmse','ndcg@10','recall@10','hit@10']]"),
    md("## 10. Live demo: one club"),
    code("import numpy as np, torch\nfrom data import load\nfrom groups import load_clubrec, aggregate, club_seen, club_context, topk_for_club\n"
         "ds = load(); model = load_clubrec(ds)\nclubs = j('clubs.json'); club = clubs[0]\n"
         "names = ds.shows.set_index('show_idx')['show_name']\nseen, loved, hated = club_context(ds)\n"
         "members = np.array(club['members'])\n"
         "for m in members:\n"
         "    h = ds.ratings[(ds.ratings.user_idx == m) & (ds.ratings.split != 'test')].sort_values('rating', ascending=False)\n"
         "    print(f'member {m}: loves', ', '.join(names[h.show_idx[:4]]), '| loved later (test):', ', '.join(names[list(loved.get(m, []))][:4]))\n"
         "with torch.no_grad():\n"
         "    S = model.score_all(torch.as_tensor(members)).numpy()\n"
         "    stars = model.rating_all(torch.as_tensor(members)).numpy()\n"
         "excl = club_seen(seen, members)\n"
         "for method in ['average', 'least_misery']:\n"
         "    top = topk_for_club(aggregate(S, method), excl, k=5)\n"
         "    print(f'\\n{method}:')\n"
         "    for s in top: print(f'  {names[s]:35s} predicted stars per member:', np.round(stars[:, s], 1))"),
]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3"}
out = Path(__file__).with_name("results_walkthrough.ipynb")
nbf.write(nb, out)
print("wrote", out)

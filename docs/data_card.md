# Data card: Netflix Prize, TV series subset

## Source
- **Netflix Prize dataset** (Netflix, 2006; public research release). Mirror used:
  `https://archive.org/download/nf_prize_dataset.tar/nf_prize_dataset.tar.gz` (697 MB).
- 100,480,507 ratings (1–5 stars, integer) by 480,189 anonymous users on 17,770 titles, 1998–2005.
  Users are anonymous integer ids; titles have a name and year.

## From titles to TV shows (`src/prepare_data.py`)
Netflix lists TV on DVD as one title per season or volume, e.g. `Friends: Season 1`, `Fawlty Towers: The Complete Set`.
1. Split each title on `:` and find the first segment that marks a season release: `Season(s) N`,
   `Series N`, `… Complete …`, `First/Second… Season/Year`, `Year N`. A `Vol. N` / `Disc N` segment only counts if a
   later segment has a season marker (this keeps `Kill Bill: Vol. 1` out).
2. Everything before that segment is the show name: `Star Trek: The Next Generation: Season 3` →
   `Star Trek: The Next Generation`.
3. **Manual review**: every detected show was printed and checked. Removed: 5 anime series (out of scope:
   general TV, not anime) and 20 music, film, or sports collections that matched `The Complete …`.
   The list is `EXCLUDE` in `prepare_data.py`.
4. Result: 964 season titles → 411 shows.

## Ratings
- A user's **show rating = mean of their season ratings** (so it can be fractional, e.g. 4.5); its date is the
  first date they rated any season of it. 3,324,696 season ratings → show-level ratings.
- **Iterated k-core**: shows with ≥ 50 raters, users with ≥ 10 rated shows, repeated until stable.

| | |
|---|---|
| Users | 43,676 |
| Shows | 403 |
| Ratings | 938,002 |
| Density | 5.3% |
| Mean rating | 3.76 |
| Shows per user | median 16, mean 21.5 |
| Dates | 2000-01-08 to 2005-12-31 |
| Rating histogram (rounded) | 1★ 83k · 2★ 66k · 3★ 170k · 4★ 291k · 5★ 328k |
| Show decades | 1950s 6 · 60s 30 · 70s 52 · 80s 61 · 90s 118 · 2000s 136 |

Most-rated: Sex and the City, The Sopranos, Friends, The Simpsons, Six Feet Under, South Park, 24.
Highest-rated (≥ 500 raters): Lost (4.67), Veronica Mars (4.54), House, M.D. (4.43).

## Split: per-user temporal
For every user, ratings are sorted by date (random tie-break, seed 386). The **latest 10% → test**, the
previous **10% → val**, the rest → train (minimum 1 each). This matches the product question, "what will
they watch *next*?", and prevents training on a user's future. Train 752,286 / val 92,858 / test 92,858.

A held-out show is **relevant** if the user rated it **≥ 4 stars**. Ranking metrics score all 403 shows
and exclude shows the user already rated in the "seen" splits.

## Known limitations and biases
- **Era**: nothing after 2005. Claude, which knows modern TV, is penalized under the free-text app prompt
  when it suggests newer shows; the catalog-constrained prompts remove that disadvantage.
- **Rented ≠ watched with friends**: these are individual DVD renters. Clubs are simulated by grouping
  real users, not observed groups.
- **Selection bias**: people rate what they chose to rent (missing not at random), so ratings skew
  positive (63% are ≥ 4★).
- **Season averaging** blurs shows whose quality changed across seasons.
- The k-core drops niche shows and light users, so results describe moderately active viewers.

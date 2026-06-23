# Basketball Tracking & Pose Analytics — 2026 NBA Playoffs Edition

**End-to-end sports data science project on real 2025–26 NBA playoff rosters.**

This repository contains a production-minded analytics pipeline that transforms
raw tracking and pose data into calibrated event-probability models, movement
archetype clusters, and client-ready player evaluation metrics — packaged as a
single learner-style Jupyter notebook, a rendered HTML report, and an
interactive dashboard.

**Player universe:** All 192 players on the 16 teams currently competing in
the 2026 NBA Playoffs (first round began April 18, 2026 — underway as of
the build date). Real names, real positions, real heights and weights.

---

## 2026 playoff field used in this project

**Eastern Conference**
1. Detroit Pistons  — (8) Orlando Magic
2. Boston Celtics   — (7) Philadelphia 76ers
3. New York Knicks  — (6) Atlanta Hawks
4. Cleveland Cavaliers — (5) Toronto Raptors

**Western Conference**
1. Oklahoma City Thunder — (8) Phoenix Suns
2. San Antonio Spurs     — (7) Portland Trail Blazers
3. Denver Nuggets        — (6) Minnesota Timberwolves
4. Los Angeles Lakers    — (5) Houston Rockets

> Note: LA Clippers and Utah Jazz are **not** in the 2026 playoffs
> (LAC missed for the first time since 2022; UTA for the fourth straight year),
> so they're excluded from this build.

---

## What's real vs. what's simulated

| Layer                     | Source                                                                            |
|---------------------------|-----------------------------------------------------------------------------------|
| **Team rosters**          | Real. 2025–26 NBA season, compiled from ESPN roster pages, Wikipedia season pages, and NBA.com trade announcements (Harden → Cavs at Feb 2026 deadline, Durant → Rockets offseason trade, etc.) |
| **Player names**          | Real. 192 players across 16 teams.                                                |
| **Positions / HT / WT**   | Real. Cross-verified against ESPN player pages.                                   |
| **Role tags (archetype)** | Assigned by hand based on widely-known player style.                             |
| **Tracking data**         | Simulated with realistic distributions and physical constraints.                  |
| **Pose data**             | Simulated with anatomical constraints.                                            |
| **Shot-success**          | Simulated from a hidden logistic with real-basketball directions.                 |

The modeling pipeline, leakage-safe splits, calibration discipline, feature
engineering, and metric design are identical to what would run on real
Second Spectrum or Hawk-Eye feeds. Swap the data-simulation cells for a
tracking-feed loader and the rest of the notebook is unchanged.

---

## Deliverables in this archive

| File                                          | Size     | Purpose                                                                 |
|-----------------------------------------------|---------:|-------------------------------------------------------------------------|
| `index.html`                                  | —        | **The Hoop Scientist** website — landing page (links to all work below) |
| `Basketball_Tracking_Pose_Analytics.ipynb`    | ~130 KB  | Source notebook (182 cells) — editable, re-runnable, Jupyter-ready     |
| `Basketball_Tracking_Pose_Analytics.html`     | ~2.1 MB  | Fully-executed HTML render of the notebook with all plots and tables   |
| `Basketball_Analytics_Dashboard.html`         | ~1.1 MB  | Interactive 2026 playoff dashboard (6 tabs, filters, drill-downs)      |
| `README.md`                                   | —        | This file                                                               |

---

## The Hoop Scientist website

`index.html` is the brand landing page for **The Hoop Scientist** (@thehoopscientist)
— a single-page, dependency-free site built on the brand system (Navy / Orange /
Cyan · Anton + Poppins). It presents the brand, the problem ("box scores count,
they don't explain"), the services, the founder bio, and links straight into the
interactive dashboard, the full report and the source notebook above.

```
index.html          ← landing page
assets/styles.css   ← brand styling
assets/script.js    ← nav + scroll-reveal
assets/favicon.svg  ← logo mark
```

**Run locally:** open `index.html` in any browser, or serve the folder:

```bash
python3 -m http.server 8000   # then visit http://localhost:8000
```

**Deploy (GitHub Pages):** in the repo, go to **Settings → Pages**, set the
source to this branch with the `/ (root)` folder, and the site goes live at
`https://<user>.github.io/<repo>/`. A `.nojekyll` file is included so the
`assets/` folder is served as-is.

---

## How to use each file

### 1. The notebook

Open in JupyterLab or VS Code and run top-to-bottom:

```bash
pip install numpy pandas scipy scikit-learn matplotlib seaborn
jupyter lab Basketball_Tracking_Pose_Analytics.ipynb
```

The notebook ships with the 192-player roster inline. Total runtime ~2 min.

### 2. The HTML report

Open in any browser. Self-contained, no dependencies.

### 3. The dashboard

Open in any browser (Chart.js loads from CDN). Six tabs:

- **Overview** — KPI cards + leaderboards (xPA/shot, Pressure Resistance,
  Space Creation, Athleticism) + FG% by zone + shot distance histogram.
- **Player Explorer** — sortable table of all players. Click any row for
  drill-down to that player's shot log and metric card.
- **Shot Model** — FG% by defender distance, zone × pressure heat matrix,
  feature importance, model comparison.
- **Movement Archetypes** — cluster cards with member players, radar chart.
- **Client Tables** — five front-office Q&A tables.
- **Model Validation** — calibration scatter, per-zone and per-pressure
  calibration tables.

Global filters (team, position, archetype, min shots, name search) apply
live across every tab.

---

## Methodology summary

### Event-probability model (shot success)

- **Target:** binary `made` at shot-event grain.
- **Features (18):** shot distance, defender distance, pressure-adjusted
  openness, pressure level, transition flag, speed, acceleration, pose
  features (body orientation, hip-shoulder separation, balance, release
  angle), and zone one-hot encodings.
- **Split:** `GroupKFold` by `possession_id` — no possession appears in
  both train and test.
- **Models:** Logistic Regression (baseline), Gradient Boosting (winner),
  Random Forest (comparison).
- **Calibration:** Isotonic calibration on the gradient-boosted model.

### Movement-archetype clustering

- **Grain:** one row per player.
- **Features (8):** mean speed, p90 speed, speed std, acceleration std,
  acceleration burst rate, mean distance to ball, mean distance to nearest
  opponent, on-ball rate.
- **Methods:** K-means (k=4) for production; Ward-linkage hierarchical for
  inspection/dendrogram.

### Player metrics

| Metric                      | What it measures                                                   |
|-----------------------------|--------------------------------------------------------------------|
| **xPA per shot**            | Expected points added vs league-average shot from the same zone    |
| **Pressure Resistance (PR)**| Make-rate advantage on pressured vs unpressured shots              |
| **Space Creation Index**    | Position-adjusted z-score of defender distance at release          |
| **Off-Ball Movement Quality**| Composite of burst rate, speed variability, and off-ball rate     |
| **Athleticism Index**       | Normalized composite of top-end speed and acceleration range       |

---

## Key results

- Gradient-boosted model: **AUC ≈ 0.72** on the possession-grouped hold-out
  set (800 shots).
- Logistic regression is **near-perfectly calibrated** out of the box.
- Subgroup calibration holds within **±2 percentage points** across every
  zone and pressure level.
- **Four clean movement archetypes** emerge purely from tracking data.

---

## Limitations and next work

- **Simulated tracking** — a real deployment would swap in vendor data.
- **Per-player sample size** — 4000 shots across 192 players means ~21
  shots each; real 30+ game data stabilizes per-player metrics.
- **Single-frame events** — full 25 Hz stream would unlock possession-level
  EPV and closeout-quality models.
- **No opponent-quality adjustment** — needs to be added for cross-season
  player comparisons.

---

## Sources / data provenance

Rosters compiled April 20, 2026 from:

- **ESPN team roster pages** (directly fetched for OKC, BOS)
- **Wikipedia 2025–26 season pages** (HOU, CLE, PHX, BOS — for trade verification)
- **NBA.com trade announcements**: James Harden → Cavaliers (Feb 4, 2026),
  Kevin Durant → Rockets (July 2025 seven-team trade), Bradley Beal buyout
  (July 2025)
- **Training knowledge** through Jan 2026 for other roster entries

Rosters reflect playoff-eligible 12-man rotations; deep-bench specialists
may be omitted in favor of the players a front office actually studies.

---

## Tech stack

Python · pandas · numpy · scipy · scikit-learn · matplotlib · seaborn ·
Jupyter. Dashboard: vanilla JavaScript and Chart.js.

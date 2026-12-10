"""Build the training and test feature tables.

Task: at a cutoff date, predict if a user visits "Cancellation
Confirmation" during the next 10 days.

- test: one cutoff, 2018-11-20.
- train: we only have logs, so we recreate the same situation with one
  "fake" cutoff per day. For each (user, cutoff) the features only use
  the events BEFORE the cutoff, and the target is a cancellation in the
  10 days AFTER it.

Outputs (folder output/):
- train_features.parquet: one row per (userId, cutoff), with `target`
- test_features.parquet: one row per test user

Usage: python build_features.py
"""
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

# Folder with train.parquet, test.parquet and example_submission.csv
# (next to the scripts by default, or set CHURN_DATA_DIR)
DATA = Path(os.environ.get("CHURN_DATA_DIR",
                           Path(__file__).resolve().parent))
OUT = Path(__file__).resolve().parent / "output"
HORIZON = pd.Timedelta(days=10)
TEST_CUTOFF = pd.Timestamp("2018-11-20")
LOGS_START = pd.Timestamp("2018-10-01")
# One cutoff per day; the last one must leave 10 days of future in the
# logs (which end on 2018-11-20)
TRAIN_CUTOFFS = pd.date_range("2018-10-08", "2018-11-10", freq="1D")

# Cancel is only ever clicked right after one of these pages
GATEWAYS = ["Downgrade", "Roll Advert", "Settings", "Thumbs Down"]
# These pages ARE the target: never used as features
LEAK_PAGES = ["Cancel", "Cancellation Confirmation"]
# In the test file, every logged-out / guest event has this user id
PLACEHOLDER_USER = "1261737"

PAGES = [
    "NextSong", "Thumbs Up", "Thumbs Down", "Home", "Add to Playlist",
    "Roll Advert", "Add Friend", "Logout", "Downgrade", "Settings", "Help",
    "Upgrade", "About", "Save Settings", "Error", "Submit Upgrade",
    "Submit Downgrade",
]
PROFILE_PAGES = [
    "Roll Advert", "Thumbs Up", "Thumbs Down", "Downgrade", "Settings",
    "Home", "Logout", "Upgrade", "Add Friend", "Add to Playlist", "Help",
    "Error",
]
SMOOTH = 50  # weight of the prior in the smoothed rates (in songs)
COLS = ["userId", "ts", "page", "level", "gender", "location", "userAgent",
        "registration", "sessionId", "itemInSession", "length", "artist",
        "auth"]

# Filled once in main(), from the training logs
CONV_RANK = pd.Series(dtype=float)
PROFILE_PRIOR = {}


def slug(page):
    """Turn a page name into a column-friendly name."""
    return page.lower().replace(" ", "_")


def load(path):
    """Load a log file, keep logged-in events and add `next_page`."""
    df = pd.read_parquet(path, columns=COLS)
    df = df[(df.auth != "Logged Out") & (df.auth != "Guest")
            & (df.userId != PLACEHOLDER_USER)]
    df = df.drop(columns="auth")
    df["time"] = pd.to_datetime(df.ts, unit="ms")
    df = df.sort_values(["userId", "ts", "itemInSession"], kind="stable")
    df = df.reset_index(drop=True)

    # Next page in the SAME session ("END" when the session stops).
    # If the next page is Cancel we hide it (it is the target).
    same_user = df.userId.eq(df.userId.shift(-1))
    same_sess = same_user & df.sessionId.eq(df.sessionId.shift(-1))
    df["next_page"] = df.page.shift(-1).where(same_sess, "END")
    df.loc[df.next_page.isin(LEAK_PAGES), "next_page"] = "LEAK"
    df["page"] = df.page.astype("category")
    df["level"] = df.level.astype("category")
    df["hour"] = df.time.dt.hour.astype("int8")
    df["weekday"] = df.time.dt.weekday.astype("int8")
    return df


def user_agent_features(ua):
    """Get the operating system and the browser from the user agent."""
    ua = ua.fillna("")
    os_name = np.select(
        [ua.str.contains("iPhone|iPad"), ua.str.contains("Android"),
         ua.str.contains("Windows"), ua.str.contains("Macintosh"),
         ua.str.contains("Linux")],
        ["ios", "android", "windows", "mac", "linux"], "other")
    browser = np.select(
        [ua.str.contains("Firefox"), ua.str.contains("Trident|MSIE"),
         ua.str.contains("Chrome"), ua.str.contains("Safari")],
        ["firefox", "ie", "chrome", "safari"], "other")
    return pd.DataFrame({"os": os_name, "browser": browser}, index=ua.index)


def gateway_conversion(df, before):
    """Compute P(Cancel right after | gateway page, level).

    The same gateway page leads 2 to 6 times more often to a
    cancellation depending on the level (free / paid).
    """
    g = df[(df.time < before) & df.page.isin(GATEWAYS)]
    keys = [g.page.astype(str), g.level.astype(str)]
    return (g.next_page == "LEAK").groupby(keys, observed=True).mean()


def gateway_conversion_by_rank(df):
    """Compute P(Cancel | page, level, rank of the page in the session).

    The rank is 1, 2, 3 or 4+ (how many times the user has already seen
    this page in the same session).
    """
    g = df[df.page.isin(GATEWAYS)]
    sess_key = g.userId.astype(str) + "_" + g.sessionId.astype(str)
    rank = g.groupby([sess_key, g.page.astype(str)], observed=True)
    rank = np.minimum(rank.cumcount() + 1, 4)
    keys = [g.page.astype(str), g["level"].astype(str), rank]
    conv = (g.next_page == "LEAK").groupby(keys, observed=True).mean()
    conv.index = conv.index.set_names(["page", "level", "rank"])
    return conv


def profile_priors(e):
    """Compute the mean number of visits per song, for each page and level.

    No target is used here, only page counts.
    """
    ct = pd.crosstab(e["level"].astype(str), e.page)
    priors = {}
    for lvl in ("free", "paid"):
        for p in PROFILE_PAGES:
            count = ct.loc[lvl, p] if p in ct else 0
            priors[(lvl, p)] = count / max(ct.loc[lvl, "NextSong"], 1)
    return priors


def per_user(values, users, index):
    """Sum `values` per user and align on `index` (0 when missing)."""
    return pd.Series(values).groupby(users.to_numpy()).sum() \
        .reindex(index, fill_value=0)


def level_profile_features(e, f, cutoff, conv):
    """Compute features measured separately at the free and paid level.

    A global rate mixes free and paid periods, where the user does not
    see the same pages (ads mostly when free, Downgrade only when paid).
    Rates are smoothed towards the population mean:
    (count + SMOOTH * mean_rate) / (songs + SMOOTH).
    """
    out = pd.DataFrame(index=f.index)
    day = pd.Timedelta(days=1)
    lvl = e["level"].astype(str)
    ct = pd.crosstab([e.userId, lvl], e.page)
    now = np.where(f.is_paid_now == 1, "paid", "free")

    rate_now = {}
    for level in ("free", "paid"):
        if level in ct.index.get_level_values(1):
            sub = ct.xs(level, level=1)
        else:
            sub = ct.iloc[:0]
        sub = sub.reindex(index=f.index, fill_value=0)
        if "NextSong" in sub:
            songs = sub["NextSong"]
        else:
            songs = pd.Series(0, index=f.index)
        out[f"songs_share_{level}"] = songs / f.n_songs.clip(lower=1)
        for p in PROFILE_PAGES:
            cnt = sub[p] if p in sub else pd.Series(0, index=f.index)
            prior = PROFILE_PRIOR.get((level, p),
                                      cnt.sum() / max(songs.sum(), 1))
            rate = (cnt + SMOOTH * prior) / (songs + SMOOTH)
            out[f"rate_{slug(p)}_per_song_{level}"] = rate
            # Ratio to the population mean (> 1 = above the mean)
            out[f"rel_{slug(p)}_{level}"] = rate / max(prior, 1e-6)
            rate_now.setdefault(p, {})[level] = rate

    # Rate at the CURRENT level (the one that matters for the next days)
    for p in PROFILE_PAGES:
        out[f"rate_{slug(p)}_per_song_now"] = np.where(
            now == "paid", rate_now[p]["paid"], rate_now[p]["free"])

    # Hazard = rate per song x recent songs per day x conversion rate
    songs_rate = f.songs_last14d_per_day.to_numpy()
    hazard = np.zeros(len(f))
    for p in GATEWAYS:
        c_now = np.array([conv.get((p, x), 0.0) for x in now])
        rate = out[f"rate_{slug(p)}_per_song_now"].to_numpy()
        hazard += rate * songs_rate * c_now
    out["hazard_profile"] = hazard
    out["p_churn10_profile"] = 1 - np.exp(-10 * hazard)

    # Ads seen while being a paid user
    ads = e[e.page == "Roll Advert"]
    ads_paid = ads[ads["level"].astype(str) == "paid"]
    n_ads = ads.groupby("userId").size().reindex(f.index, fill_value=0)
    n_ads_paid = ads_paid.groupby("userId").size() \
        .reindex(f.index, fill_value=0)
    out["paid_ads_share"] = n_ads_paid / n_ads.clip(lower=1)
    out["paid_ads_per_day"] = n_ads_paid / f.days_observed
    recent = ads_paid[ads_paid.time >= cutoff - pd.Timedelta(days=14)]
    out["paid_ads_last14d_per_day"] = (
        recent.groupby("userId").size().reindex(f.index, fill_value=0)
        / f.days_observed.clip(upper=14))
    out["paid_ads_x_paid_now"] = out.paid_ads_per_day * f.is_paid_now

    # Recent gateways count more (exponential decay with the age)
    gl = e[e.page.isin(GATEWAYS)]
    age = ((cutoff - gl.time) / day).to_numpy()
    keys = pd.MultiIndex.from_arrays([gl.page.astype(str),
                                      gl["level"].astype(str)])
    w_conv = conv.reindex(keys).fillna(0).to_numpy()
    for tau in (2, 5, 10):
        decay = np.exp(-age / tau)
        out[f"gateway_decay{tau}d"] = per_user(decay, gl.userId, f.index)
        out[f"hazard_decay{tau}d"] = per_user(
            decay * w_conv, gl.userId, f.index) / tau
    songs_ev = e[e.page == "NextSong"]
    decay = np.exp(-((cutoff - songs_ev.time) / day).to_numpy() / 5)
    out["songs_decay5d"] = per_user(decay, songs_ev.userId, f.index)

    # Last session before the cutoff
    last_sess = e.groupby("userId").sessionId.last()
    ls = e[e.sessionId.to_numpy()
           == last_sess.reindex(e.userId).to_numpy()]
    lg = ls.groupby("userId")
    out["last_sess_events"] = lg.size().reindex(f.index, fill_value=0)
    out["last_sess_songs"] = (ls.page == "NextSong").groupby(ls.userId) \
        .sum().reindex(f.index, fill_value=0)
    out["last_sess_gateways"] = ls.page.isin(GATEWAYS) \
        .groupby(ls.userId).sum().reindex(f.index, fill_value=0)
    keys = pd.MultiIndex.from_arrays([ls.page.astype(str),
                                      ls["level"].astype(str)])
    out["last_sess_hazard"] = per_user(
        conv.reindex(keys).fillna(0).to_numpy(), ls.userId, f.index)
    out["last_sess_ended_logout"] = (
        (lg.page.last().astype(str) == "Logout").astype("int8")
        .reindex(f.index, fill_value=0))

    # "Fatigue": the conversion of a gateway grows with the number of
    # times the user has already seen it in the same session
    sess_key = e.userId.astype(str) + "_" + e.sessionId.astype(str)
    gmask = e.page.isin(GATEWAYS)
    gk = e[gmask]
    rank = gk.groupby([sess_key[gmask], gk.page.astype(str)],
                      observed=True).cumcount() + 1
    rank = np.minimum(rank.to_numpy(), 4)
    keys = pd.MultiIndex.from_arrays([gk.page.astype(str),
                                      gk["level"].astype(str), rank])
    conv_k = CONV_RANK.reindex(keys).to_numpy()
    conv_base = conv.reindex(keys.droplevel(2)).fillna(0).to_numpy()
    conv_k = np.where(np.isnan(conv_k), conv_base, conv_k)
    out["hazard_fatigue"] = (per_user(conv_k, gk.userId, f.index)
                             / f.days_observed)
    recent = (cutoff - gk.time).to_numpy() <= np.timedelta64(14, "D")
    out["hazard_fatigue_last14d"] = (
        per_user(conv_k * recent, gk.userId, f.index)
        / f.days_observed.clip(upper=14))
    out["p_churn10_fatigue"] = 1 - np.exp(-10 * out.hazard_fatigue_last14d)

    # Ads and thumbs down per session
    is_ad = e.page == "Roll Advert"
    ads_sess = ads.groupby([ads.userId, sess_key[is_ad]]).size()
    n_sess = sess_key.groupby(e.userId).nunique().reindex(f.index)
    ag = ads_sess.groupby(level=0)
    out["ads_per_session"] = (ag.sum().reindex(f.index, fill_value=0)
                              / n_sess).fillna(0)
    out["max_ads_in_session"] = ag.max().reindex(f.index, fill_value=0)
    out["frac_sessions_3plus_ads"] = (
        (ads_sess >= 3).groupby(level=0).sum()
        .reindex(f.index, fill_value=0) / n_sess).fillna(0)
    is_td = e.page == "Thumbs Down"
    td = e[is_td]
    td_sess = td.groupby([td.userId, sess_key[is_td]]).size()
    out["max_thumbs_down_in_session"] = td_sess.groupby(level=0).max() \
        .reindex(f.index, fill_value=0)
    gw_sess = gk.groupby([gk.userId, sess_key[gmask]]).size()
    out["frac_sessions_3plus_gateways"] = (
        (gw_sess >= 3).groupby(level=0).sum()
        .reindex(f.index, fill_value=0) / n_sess).fillna(0)
    return out


def features_at(df, cutoff, conv):
    """Compute all the features of every user at one cutoff date."""
    start = LOGS_START
    e = df[(df.time < cutoff) & (df.time >= start)
           & ~df.page.isin(LEAK_PAGES)]
    e = e.assign(page=e.page.cat.remove_unused_categories())
    grp = e.groupby("userId", sort=True)
    f = pd.DataFrame(index=grp.size().index)
    day = pd.Timedelta(days=1)

    # Profile
    first = grp.first()
    f["gender_m"] = (first.gender == "M").astype("int8")
    f = f.join(user_agent_features(first.userAgent))
    f["account_age_days"] = (cutoff - first.registration) / day

    # Observation window and recency
    t_first, t_last = grp.time.min(), grp.time.max()
    f["days_observed"] = ((cutoff - t_first) / day).clip(lower=1)
    f["days_since_last_event"] = (cutoff - t_last) / day
    f["registered_before_window"] = (first.registration < start) \
        .astype("int8")

    # Activity
    f["n_events"] = grp.size()
    songs = e[e.page == "NextSong"]
    sg = songs.groupby("userId")
    f["n_songs"] = sg.size().reindex(f.index, fill_value=0)
    f["listen_hours"] = (sg.length.sum() / 3600) \
        .reindex(f.index, fill_value=0)
    f["n_artists"] = sg.artist.nunique().reindex(f.index, fill_value=0)
    f["artist_diversity"] = f.n_artists / f.n_songs.clip(lower=1)
    f["avg_song_length"] = sg.length.mean().reindex(f.index)

    sess = e.groupby(["userId", "sessionId"]).agg(
        start=("time", "min"), end=("time", "max"), n=("page", "size"))
    sess["dur_min"] = (sess.end - sess.start) / pd.Timedelta(minutes=1)
    sgrp = sess.groupby(level="userId")
    f["n_sessions"] = sgrp.size()
    f["avg_session_min"] = sgrp.dur_min.mean()
    f["avg_events_per_session"] = sgrp.n.mean()
    f["max_session_min"] = sgrp.dur_min.max()
    gaps = sess.reset_index().sort_values(["userId", "start"])
    gaps["gap_h"] = (gaps.groupby("userId").start.diff()
                     / pd.Timedelta(hours=1))
    f["avg_gap_between_sessions_h"] = gaps.groupby("userId").gap_h.mean()

    f["n_active_days"] = e.assign(d=e.time.dt.normalize()) \
        .groupby("userId").d.nunique()
    f["active_day_ratio"] = f.n_active_days / f.days_observed.clip(lower=1)

    # Rates (a longer history should not mean bigger values)
    f["songs_per_day"] = f.n_songs / f.days_observed
    f["sessions_per_day"] = f.n_sessions / f.days_observed
    f["songs_per_session"] = f.n_songs / f.n_sessions
    f["listen_hours_per_active_day"] = (f.listen_hours
                                        / f.n_active_days.clip(lower=1))

    # Counts and rates per page
    pc = pd.crosstab(e.userId, e.page).reindex(
        index=f.index, columns=PAGES, fill_value=0)
    for p in PAGES:
        if p == "NextSong":
            continue
        f[f"n_{slug(p)}"] = pc[p]
        f[f"{slug(p)}_per_100songs"] = 100 * pc[p] / f.n_songs.clip(lower=1)
        f[f"{slug(p)}_per_day"] = pc[p] / f.days_observed
    thumbs = (pc["Thumbs Up"] + pc["Thumbs Down"]).clip(lower=1)
    f["thumbs_down_ratio"] = pc["Thumbs Down"] / thumbs

    # Recent windows and trend
    for w in (3, 7, 14):
        r = e[e.time >= cutoff - pd.Timedelta(days=w)]
        span = f.days_observed.clip(upper=w)
        f[f"songs_last{w}d_per_day"] = (
            r[r.page == "NextSong"].groupby("userId").size()
            .reindex(f.index, fill_value=0) / span)
        f[f"sessions_last{w}d"] = r.groupby("userId").sessionId.nunique() \
            .reindex(f.index, fill_value=0)
        if w in (7, 14):
            rpc = pd.crosstab(r.userId, r.page).reindex(
                index=f.index, columns=PAGES, fill_value=0)
            for p in GATEWAYS + ["Thumbs Up", "Error", "Help",
                                 "Submit Downgrade", "Upgrade"]:
                f[f"{slug(p)}_last{w}d_per_day"] = rpc[p] / span
    prev = e[(e.time >= cutoff - pd.Timedelta(days=14))
             & (e.time < cutoff - pd.Timedelta(days=7))]
    prev_songs = prev[prev.page == "NextSong"].groupby("userId").size() \
        .reindex(f.index, fill_value=0)
    # > 1 means the user listens more than the week before
    f["songs_trend_7d"] = (f.songs_last7d_per_day * 7 + 1) / (prev_songs + 1)
    f["songs_recent_vs_overall"] = (f.songs_last7d_per_day
                                    / f.songs_per_day.clip(lower=1e-3))

    # Subscription level
    last = grp.last()
    f["is_paid_now"] = (last.level == "paid").astype("int8")
    f["paid_frac"] = (e.level == "paid").groupby(e.userId).mean()
    lvl = e["level"].astype(str)
    lvl_change = lvl.ne(lvl.shift()) & e.userId.eq(e.userId.shift())
    f["level_changes_per_day"] = (lvl_change.groupby(e.userId).sum()
                                  / f.days_observed)
    lc_time = e.time.where(lvl_change).groupby(e.userId).max()
    # 99 = never happened
    f["days_since_level_change"] = ((cutoff - lc_time) / day) \
        .reindex(f.index).fillna(99)
    for p in GATEWAYS + ["Submit Downgrade", "Upgrade", "Error", "Help"]:
        is_p = e.page == p
        t = e.time[is_p].groupby(e.userId[is_p]).max()
        f[f"days_since_last_{slug(p)}"] = ((cutoff - t) / day) \
            .reindex(f.index).fillna(99)

    f["night_frac"] = e.hour.lt(6).groupby(e.userId).mean()

    # What the user does right AFTER a gateway page (Cancel excluded)
    gw = e[e.page.isin(GATEWAYS) & (e.next_page != "LEAK")]
    reactions = [
        ("Downgrade", "END"), ("Downgrade", "Logout"),
        ("Downgrade", "NextSong"), ("Downgrade", "Submit Downgrade"),
        ("Roll Advert", "END"), ("Roll Advert", "Logout"),
        ("Roll Advert", "NextSong"), ("Roll Advert", "Upgrade"),
        ("Settings", "Help"), ("Settings", "Logout"),
        ("Settings", "Save Settings"), ("Thumbs Down", "END"),
        ("Thumbs Down", "Help"), ("Thumbs Down", "Logout"),
    ]
    for p, nxt in reactions:
        s = gw[gw.page == p]
        f[f"react_{slug(p)}_to_{slug(nxt)}"] = (
            (s.next_page == nxt).groupby(s.userId).mean().reindex(f.index))

    # Hazard per day = sum over pages of visits per day x conversion
    gl = e[e.page.isin(GATEWAYS)]
    cnt = gl.groupby(["userId", gl.page.astype(str), gl.level.astype(str)],
                     observed=True).size()
    weight = cnt * conv.reindex(cnt.index.droplevel(0)).fillna(0).to_numpy()
    f["hazard_hist"] = (weight.groupby(level="userId").sum()
                        .reindex(f.index, fill_value=0) / f.days_observed)
    # Same thing on the last 7 / 14 days, at the CURRENT level
    lvl_now = np.where(f.is_paid_now == 1, "paid", "free")
    for w in (7, 14):
        hazard = np.zeros(len(f))
        for p in GATEWAYS:
            c_now = np.array([conv.get((p, x), 0.0) for x in lvl_now])
            hazard += f[f"{slug(p)}_last{w}d_per_day"].to_numpy() * c_now
        f[f"hazard_last{w}d"] = hazard
    # Probability of at least one cancel in 10 days (Poisson model)
    f["p_churn10_hist"] = 1 - np.exp(-10 * f.hazard_hist)
    f["p_churn10_last7d"] = 1 - np.exp(-10 * f.hazard_last7d)
    f["p_churn10_last14d"] = 1 - np.exp(-10 * f.hazard_last14d)
    n_gw = pc[GATEWAYS].sum(axis=1)
    f["gateways_per_day"] = n_gw / f.days_observed
    f["gateways_per_100songs"] = 100 * n_gw / f.n_songs.clip(lower=1)
    for p in GATEWAYS:
        f[f"share_{slug(p)}_in_gateways"] = pc[p] / n_gw.clip(lower=1)

    f = f.join(level_profile_features(e, f, cutoff, conv))

    # Final cleaning
    f = pd.get_dummies(f, columns=["os", "browser"], dtype="int8")
    react_cols = [c for c in f.columns if c.startswith("react_")]
    f[react_cols] = f[react_cols].fillna(-1)  # -1 = never saw the page
    f["avg_gap_between_sessions_h"] = f.avg_gap_between_sessions_h \
        .fillna(f.days_observed * 24)
    f["avg_song_length"] = f.avg_song_length.fillna(0)
    f = f.fillna(0)
    f["cutoff"] = cutoff
    return f.copy()


def main():
    """Build and save the training and test feature tables."""
    global CONV_RANK
    OUT.mkdir(parents=True, exist_ok=True)
    print("Loading train...")
    tr = load(DATA / "train.parquet")
    cancel_time = tr[tr.page == "Cancellation Confirmation"] \
        .groupby("userId").time.min()

    # Conversion rates: 7 numbers estimated on the whole training file.
    # One user changes them by at most one cancel out of hundreds, so
    # this does not leak a user's own target into their features.
    conv = gateway_conversion(tr, before=TEST_CUTOFF)
    print("Gateway -> Cancel conversion:\n", conv.round(4))
    CONV_RANK = gateway_conversion_by_rank(tr)
    PROFILE_PRIOR.update(profile_priors(tr[tr.time < TEST_CUTOFF]))

    parts = []
    for c in TRAIN_CUTOFFS:
        # Only users who have not cancelled before the cutoff
        churned_before = cancel_time.index[cancel_time < c]
        f = features_at(tr[~tr.userId.isin(churned_before)], c, conv)
        ct = cancel_time.reindex(f.index)
        f["target"] = ((ct >= c) & (ct < c + HORIZON)).astype("int8")
        print(f"cutoff {c.date()}: {len(f)} users, "
              f"churn rate {f.target.mean():.3f}")
        parts.append(f)
    train = pd.concat(parts).reset_index()
    train.to_parquet(OUT / "train_features.parquet", index=False)
    del tr

    print("Loading test...")
    te = load(DATA / "test.parquet")
    test = features_at(te, TEST_CUTOFF, conv).reset_index()
    # Same columns as train (an os / browser value can be missing)
    test = test.reindex(columns=[c for c in train.columns if c != "target"],
                        fill_value=0)
    test.to_parquet(OUT / "test_features.parquet", index=False)
    print("train", train.shape, "test", test.shape)


if __name__ == "__main__":
    main()

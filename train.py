import json
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score

tr_df = pd.read_csv("data/train_test.csv"); va = pd.read_csv("data/validation.csv")
tmpl = pd.read_csv("data/validation_predictions_template.csv"); dec = pd.read_csv("data/december_chart_inputs.csv")
ex = [c for c in tr_df.columns if c not in va.columns]
tg = [c for c in ex if c.lower() in ("rate","price","target","total_rate","linehaul_rate")]
tg = tg[0] if tg else (ex[0] if len(ex)==1 else None)
if tg is None: raise SystemExit("cant find target " + str(ex))
print("target", tg)

for d in (tr_df, va, dec):
    for c in ["pickup","delivery","equipment"]: d[c] = d[c].astype(str).str.strip().str.title()
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    d["distance"] = pd.to_numeric(d["distance"], errors="coerce"); d["weight"] = pd.to_numeric(d["weight"], errors="coerce")
tr_df[tg] = pd.to_numeric(tr_df[tg], errors="coerce")

n0 = len(tr_df)
df = tr_df.drop_duplicates()
df = df.dropna(subset=["pickup","delivery","equipment","date","distance","weight",tg])
df = df[(df[tg]>0)&(df.distance>0)&(df.weight>0)]
r = df[tg]/df.distance
m = r.groupby(df.equipment).transform("median")
mad = (r-m).abs().groupby(df.equipment).transform("median")*1.4826+1e-9
df = df[(r-m).abs()/mad <= 6]
dq = {"rows_in":n0,"rows_kept":len(df),"rows_removed":n0-len(df)}

for c in ["pickup","delivery","equipment"]:
    vc = df[c].value_counts(); keep = vc[vc>=20].index
    dq["rare_"+c] = int((~df[c].isin(keep)).sum())
    for d in (df, va, dec): d[c] = d[c].where(d[c].isin(keep), "Other")
print(dq)

df = df.sort_values("date").reset_index(drop=True)
df["ly"] = np.log(df[tg])
for d in (df, va, dec): d["lane"] = d.pickup+"->"+d.delivery

alld = pd.concat([df.date, va.date, dec.date]).dropna()
hol = np.array(USFederalHolidayCalendar().holidays(alld.min()-pd.Timedelta(days=400), alld.max()+pd.Timedelta(days=400)), dtype="datetime64[D]")
t0 = df.date.min()

def fx(d):
    X = d[["pickup","delivery","equipment","lane","distance","weight"]].copy()
    X["log_dist"] = np.log1p(d.distance); X["log_wt"] = np.log1p(d.weight)
    X["wt_per_mile"] = d.weight/d.distance
    X["wt_x_dist"] = X.log_wt*X.log_dist
    X["dow"] = d.date.dt.dayofweek; X["month"] = d.date.dt.month; X["dom"] = d.date.dt.day
    X["dayofyear"] = d.date.dt.dayofyear
    X["week"] = d.date.dt.isocalendar().week.astype(int)
    X["t"] = (d.date-t0).dt.days/365
    X["is_weekend"] = (X.dow>=5).astype(int)
    X["month_end"] = d.date.dt.is_month_end.astype(int)
    dv = d.date.values.astype("datetime64[D]")
    ix = np.searchsorted(hol, dv)
    X["days_to_hol"] = (hol[ix]-dv).astype(int)
    X["days_from_hol"] = (dv-hol[ix-1]).astype(int)
    xm = pd.to_datetime(d.date.dt.year.astype(str)+"-12-25")
    dd = (d.date-xm).dt.days
    xm2 = pd.to_datetime((d.date.dt.year-1).astype(str)+"-12-25")
    dd2 = (d.date-xm2).dt.days
    X["days_to_xmas"] = np.where(dd.abs()<dd2.abs(), dd, dd2)
    return X

def te(ref, d, same):
    o = pd.DataFrame(index=d.index)
    for nm, ks in (("lane",["lane"]),("le",["lane","equipment"])):
        if same:
            g = d.groupby(ks)["ly"]; n = g.cumcount(); s = g.cumsum()-d["ly"]
            o[nm+"_mu"] = s/n.replace(0,np.nan); o[nm+"_n"] = n
        else:
            st = ref.groupby(ks)["ly"].agg(["mean","count"]).rename(columns={"mean":nm+"_mu","count":nm+"_n"}).reset_index()
            j = d[ks].merge(st, on=ks, how="left")
            o[nm+"_mu"] = j[nm+"_mu"].values; o[nm+"_n"] = j[nm+"_n"].fillna(0).values
    return o

K = {c: sorted(set(df[c])|set(va[c])|set(dec[c])) for c in ["pickup","delivery","equipment","lane"]}
def feats(d, ref, same):
    X = fx(d).join(te(ref, d, same))
    for c in K: X[c] = pd.Categorical(X[c], categories=K[c])
    return X

def mm(): return HistGradientBoostingRegressor(loss="squared_error", learning_rate=0.05, max_iter=600, max_leaf_nodes=31, min_samples_leaf=30, l2_regularization=1.0, early_stopping=True, validation_fraction=0.1, n_iter_no_change=30, random_state=42, categorical_features="from_dtype")
def ms(t,p): return {"MAE":float(mean_absolute_error(t,p)),"MAPE":float(mean_absolute_percentage_error(t,p)),"R2":float(r2_score(t,p))}

cut = df.date.max()-pd.Timedelta(days=60)
dtr = df[df.date<=cut]; dho = df[df.date>cut]
t = dho[tg]
res = {"data_quality":dq}
res["baseline_mean"] = ms(t, np.full(len(dho), dtr[tg].mean()))
res["baseline_rate_per_mile"] = ms(t, dho.distance*(dtr[tg]/dtr.distance).median())
lm = dtr.groupby("lane")[tg].median()
res["baseline_lane_median"] = ms(t, dho.lane.map(lm).fillna(dtr[tg].median()))
mod = mm().fit(feats(dtr,dtr,True), dtr.ly)
res["hist_gbm_time_holdout"] = ms(t, np.exp(mod.predict(feats(dho,dtr,False))))

cv = []
for i, j in TimeSeriesSplit(5).split(df):
    a, b = df.iloc[i], df.iloc[j]
    mo = mm().fit(feats(a,a,True), a.ly)
    cv.append(ms(b[tg], np.exp(mo.predict(feats(b,a,False)))))
res["hist_gbm_timeseries_cv_mean"] = {k: float(np.mean([q[k] for q in cv])) for k in cv[0]}
print(json.dumps(res, indent=2))
json.dump(res, open("report_metrics.json","w"), indent=2)

f = mm().fit(feats(df,df,True), df.ly)
va["predicted_rate"] = np.exp(f.predict(feats(va,df,False)))
out = tmpl[["load_id"]].merge(va[["load_id","predicted_rate"]], on="load_id", how="left")
assert out.predicted_rate.notna().all() and len(out)==12000
out["predicted_rate"] = out.predicted_rate.round(2).clip(lower=1)
out.to_csv("validation_predictions.csv", index=False)
dec["predicted_rate"] = np.clip(np.exp(f.predict(feats(dec,df,False))).round(2), 1, None)
dec[["pickup","delivery","distance","equipment","weight","date","predicted_rate"]].to_csv("december_predictions.csv", index=False)
print("dec min/max/std", dec.predicted_rate.min(), dec.predicted_rate.max(), dec.predicted_rate.std())
if dec.predicted_rate.std() < 1e-6: print("WARNING december flat")

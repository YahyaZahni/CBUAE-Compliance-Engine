"""Traffic classifier for NW-05 (Step 5): which application does a flow carry, and is it cleartext or encrypted?

A port rule decides every flow whose port tells the truth. This model is only for the rest: a cleartext application on
the port of an encrypted service (HTTP on 443, Telnet on 22). It therefore sees nothing but the shape of the traffic:
packet and byte counts, packet sizes and timing, as any NetFlow v3 exporter records them without reading the content.
Left out on purpose: ports and addresses (what a disguised service gets wrong), nDPI's label and the DNS/FTP fields
(they come from reading the content), and TTL and TCP window sizes (they identify the network a flow was captured in,
not its application).

The model is a gradient-boosted tree ensemble over applications. A flow's score is the log-odds that its application is
one of the cleartext ones. Flows without a data packet cannot be judged by anybody and are not classified.

Training runs on one thread. XGBoost grows other trees when it gets another number of threads, so the same data and seed
would give another model on another computer.
"""
import numpy as np
import pandas as pd
from scipy.special import logsumexp

from . import ocsf
from .formats import FLOW_STATS

APPS = {91: "TLS", 92: "SSH", 88: "RDP", 7: "HTTP", 1: "FTP", 3: "SMTP", 4: "IMAP", 2: "POP3", 77: "TELNET"}
ENCRYPTED = {"TLS", "SSH", "RDP"}
SIZE_BINS = [c for c in FLOW_STATS if c.startswith("NUM_PKTS")]
TIMING = ["duration", "in_duration_share", "in_iat_avg", "in_iat_cv", "in_iat_max", "in_iat_min",
          "out_iat_avg", "out_iat_cv", "out_iat_max", "out_iat_min"]
PARAMS = {"objective": "multi:softprob", "eta": 0.1, "max_depth": 6, "min_child_weight": 5, "subsample": 0.8,
          "colsample_bytree": 0.8, "tree_method": "hist", "nthread": 1, "eval_metric": "mlogloss"}


def features(f: pd.DataFrame) -> pd.DataFrame:
    """Model inputs from NetFlow v3 columns. Sizes are also given as shares and averages, which do not grow with the
    length of a session and so carry over better between networks."""
    pin, pout = f.IN_PKTS.clip(lower=1), f.OUT_PKTS.clip(lower=1)
    n = f[SIZE_BINS].sum(axis=1).clip(lower=1)
    x = {"in_pkts": f.IN_PKTS, "out_pkts": f.OUT_PKTS, "in_bytes": f.IN_BYTES, "out_bytes": f.OUT_BYTES,
         "in_mean_size": f.IN_BYTES / pin, "out_mean_size": f.OUT_BYTES / pout,
         "bytes_out_per_in": f.OUT_BYTES / f.IN_BYTES.clip(lower=1), "pkts_out_per_in": f.OUT_PKTS / pin,
         "longest_pkt": f.LONGEST_FLOW_PKT, "shortest_pkt": f.SHORTEST_FLOW_PKT,
         **{"share_" + c[9:-6].lower(): f[c] / n for c in SIZE_BINS},
         "duration": f.FLOW_DURATION_MILLISECONDS,
         "in_duration_share": f.DURATION_IN / f.FLOW_DURATION_MILLISECONDS.clip(lower=1)}
    for side, name in (("SRC_TO_DST", "in"), ("DST_TO_SRC", "out")):
        x[f"{name}_iat_avg"], x[f"{name}_iat_max"], x[f"{name}_iat_min"] = (f[f"{side}_IAT_{k}"] for k in ("AVG", "MAX", "MIN"))
        x[f"{name}_iat_cv"] = f[f"{side}_IAT_STDDEV"] / f[f"{side}_IAT_AVG"].clip(lower=1)
    return pd.DataFrame(x).astype(float)


def classifiable(f: pd.DataFrame) -> pd.Series:
    """TCP, both sides talked (four packets each way) and at least one packet carried data."""
    return (f.PROTOCOL == 6) & (f.IN_PKTS >= 4) & (f.OUT_PKTS >= 4) & (f.LONGEST_FLOW_PKT > 65)


def load_corpus(path) -> pd.DataFrame:
    """Labelled NetFlow v3 flows of the applications the model knows."""
    d = pd.read_csv(path)
    d["app"] = d.L7_PROTO.astype(float).astype(int).map(APPS)
    return d[d.app.notna() & classifiable(d)].reset_index(drop=True)


def evidence_flows(path) -> pd.DataFrame:
    """Flows of the evidence base (OCSF 4001) with the NetFlow v3 column names. No label is read."""
    rows = []
    for e in ocsf.read_jsonl_gz(path):
        t, c = e["traffic"], e["connection_info"]
        rows.append({"uid": e["metadata"]["uid"], "time_ms": e["time"], "src_asset": e["src_endpoint"].get("uid"),
                     "dst_asset": e["dst_endpoint"].get("uid"), "src_zone": e["src_endpoint"].get("zone"),
                     "dst_zone": e["dst_endpoint"].get("zone"), "L4_DST_PORT": e["dst_endpoint"]["port"], "PROTOCOL": c["protocol_num"],
                     "IN_BYTES": t["bytes_in"], "OUT_BYTES": t["bytes_out"], "IN_PKTS": t["packets_in"],
                     "OUT_PKTS": t["packets_out"], "FLOW_DURATION_MILLISECONDS": e["duration"],
                     **{k.upper(): v for k, v in e.get("unmapped", {}).get("netflow_v3", {}).items()}})
    return pd.DataFrame(rows)


def balanced(app: pd.Series) -> np.ndarray:
    """Training weights that make every application count alike (a rare one at most 20 times its size)."""
    share = app.value_counts(normalize=True)
    return app.map((1 / (len(share) * share)).clip(upper=20)).to_numpy()


def cleartext_log_odds(margins, classes):
    clear = np.array([a not in ENCRYPTED for a in classes])
    return logsumexp(margins[:, clear], axis=1) - logsumexp(margins[:, ~clear], axis=1)


class FlowClassifier:
    """Gradient-boosted trees. `columns`: optional subset of features(). The number of rounds is chosen by early stopping
    on a random tenth of the corpus."""

    def __init__(self, columns=None, seed=0):
        self.columns, self.seed = columns, seed

    def fit(self, corpus: pd.DataFrame, rounds=400):
        import xgboost as xgb
        x = features(corpus)
        self.columns = list(self.columns or x.columns)
        self.classes = sorted(corpus.app.unique())
        y = corpus.app.map({a: i for i, a in enumerate(self.classes)}).to_numpy()
        w = balanced(corpus.app)
        hold = np.random.default_rng(self.seed).random(len(x)) < 0.1
        tr, va = (xgb.DMatrix(x.loc[m, self.columns], label=y[m], weight=w[m]) for m in (~hold, hold))
        self.booster = xgb.train({**PARAMS, "num_class": len(self.classes), "seed": self.seed}, tr, rounds,
                                 evals=[(va, "holdout")], early_stopping_rounds=20, verbose_eval=False)
        return self

    @classmethod
    def load(cls, folder):
        """The classifier Step 5 saved in `folder`."""
        import json

        import xgboost as xgb
        info = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        m = cls(info["features"])
        m.classes, m.booster = info["classes"], xgb.Booster(model_file=folder / "flow_model.json")
        return m

    def margins(self, flows: pd.DataFrame, contributions=False) -> np.ndarray:
        """Raw score of every application. contributions: split by TreeSHAP into one part per feature and a constant."""
        import xgboost as xgb
        return self.booster.predict(xgb.DMatrix(features(flows)[self.columns]), output_margin=not contributions, pred_contribs=contributions,
                                    iteration_range=(0, self.booster.best_iteration + 1))

    def score(self, flows) -> np.ndarray:
        """Log-odds of cleartext."""
        return cleartext_log_odds(self.margins(flows), self.classes)

    def application(self, flows) -> np.ndarray:
        return np.array(self.classes)[self.margins(flows).argmax(1)]


class LinearClassifier(FlowClassifier):
    """The simple alternative: multinomial logistic regression on the logarithms of the same features."""

    def fit(self, corpus):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from threadpoolctl import threadpool_limits
        self.classes = sorted(corpus.app.unique())
        self.model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, C=1.0))
        with threadpool_limits(1):                # as above: the same result on every computer
            self.model.fit(np.log1p(features(corpus).clip(lower=0)), corpus.app, logisticregression__sample_weight=balanced(corpus.app))
        return self

    def margins(self, flows):
        return self.model.decision_function(np.log1p(features(flows).clip(lower=0)))

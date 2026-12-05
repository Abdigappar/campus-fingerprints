"""Stage 2 - Generative models: can we share fake students instead of real ones?

We train two small models on the student table (7 behaviour features +
early_score + the at_risk label):
* a VAE (Variational Autoencoder) with a 2-D latent space, so we can draw it;
* a WGAN-GP (Wasserstein GAN with gradient penalty).

Checks
* latent space plot and interpolation between two real students (VAE);
* beta sweep for the VAE (beta = weight of the KL term);
* mode collapse test: do synthetic students cover all 5 behaviour clusters?
* quality metric: C2ST - a classifier tries to tell real from fake
  (AUC 0.5 = impossible = perfect fakes); plus the mean KS statistic;
* TSTR: train on synthetic, test on real;
* privacy: distance to the closest real record (DCR) and a simple
  membership-inference test.
Every number: mean ± std over 5 seeds.

Run:  python -m src.stage2_generative
"""
import joblib
import numpy as np
import pandas as pd
import torch
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from torch import nn

from src.common import PALETTE, load_features, mean_std, plt, save_fig, save_json
from src.config import ACTIVITY_FEATURES, MODELS_DIR, SEED, SEEDS, TARGET, WINDOW_DAYS

torch.set_num_threads(2)
COLS = ACTIVITY_FEATURES + ["early_score", TARGET]
X_COLS = ACTIVITY_FEATURES + ["early_score"]
BETAS = [0.1, 0.5, 1.0, 2.0, 5.0]


# ----------------------------------------------------------------- models --
class VAE(nn.Module):
    def __init__(self, d, latent=2, h=64):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        self.mu, self.logvar = nn.Linear(h, latent), nn.Linear(h, latent)
        self.dec = nn.Sequential(nn.Linear(latent, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(),
                                 nn.Linear(h, d))
        self.latent = latent

    def encode(self, x):
        e = self.enc(x)
        return self.mu(e), self.logvar(e)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)  # reparameterisation trick
        return self.dec(z), mu, logvar

    def sample(self, n):
        return self.dec(torch.randn(n, self.latent))


def train_vae(X, beta=1.0, seed=0, epochs=40, bs=256):
    torch.manual_seed(seed)
    m = VAE(X.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    Xt = torch.tensor(X, dtype=torch.float32)
    for _ in range(epochs):
        for b in torch.randperm(len(Xt)).split(bs):
            x = Xt[b]
            rec, mu, logvar = m(x)
            recon = ((rec - x) ** 2).sum(1).mean()
            kl = (-0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum(1)).mean()
            loss = recon + beta * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        rec, mu, logvar = m(Xt)
        recon = float(((rec - Xt) ** 2).sum(1).mean())
        kl = float((-0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum(1)).mean())
    return m, recon, kl


def mlp(d_in, d_out, h=128):
    return nn.Sequential(nn.Linear(d_in, h), nn.LeakyReLU(0.2), nn.Linear(h, h),
                         nn.LeakyReLU(0.2), nn.Linear(h, d_out))


def train_wgan(X, seed=0, steps=2500, bs=256, z_dim=16, n_critic=5, lam=10.0):
    torch.manual_seed(seed)
    G, D = mlp(z_dim, X.shape[1]), mlp(X.shape[1], 1)
    og = torch.optim.Adam(G.parameters(), lr=1e-4, betas=(0.5, 0.9))
    od = torch.optim.Adam(D.parameters(), lr=1e-4, betas=(0.5, 0.9))
    Xt = torch.tensor(X, dtype=torch.float32)
    for _ in range(steps):
        for _ in range(n_critic):
            real = Xt[torch.randint(len(Xt), (bs,))]
            fake = G(torch.randn(bs, z_dim)).detach()
            eps = torch.rand(bs, 1)
            mix = (eps * real + (1 - eps) * fake).requires_grad_(True)
            grad = torch.autograd.grad(D(mix).sum(), mix, create_graph=True)[0]
            gp = ((grad.norm(2, dim=1) - 1) ** 2).mean()   # gradient penalty
            loss_d = D(fake).mean() - D(real).mean() + lam * gp
            od.zero_grad()
            loss_d.backward()
            od.step()
        loss_g = -D(G(torch.randn(bs, z_dim))).mean()
        og.zero_grad()
        loss_g.backward()
        og.step()
    G.z_dim = z_dim
    return G


# ------------------------------------------------------------ evaluation --
def to_table(S, scaler) -> pd.DataFrame:
    """Back from z-scores to real units, and make values physically valid."""
    df = pd.DataFrame(scaler.inverse_transform(np.asarray(S, dtype=np.float64)), columns=COLS)
    for c in ["forum_share", "quiz_share", "content_share"]:
        df[c] = df[c].clip(0, 1)
    df["active_days"] = df["active_days"].clip(0, WINDOW_DAYS).round()
    df["first_active_day"] = df["first_active_day"].clip(0, WINDOW_DAYS).round()
    df[["log_clicks", "log_clicks_per_day"]] = df[["log_clicks", "log_clicks_per_day"]].clip(lower=0)
    df["early_score"] = df["early_score"].clip(0, 100)
    df[TARGET] = (df[TARGET] > 0.5).astype(int)
    return df


def c2st_auc(real: pd.DataFrame, fake: pd.DataFrame, seed=0) -> float:
    """Classifier two-sample test. 0.5 = cannot tell fake from real."""
    n = min(len(real), len(fake), 5000)
    A = real.sample(n, random_state=seed)[COLS].values
    B = fake.sample(n, random_state=seed)[COLS].values
    X = StandardScaler().fit_transform(np.vstack([A, B]))
    # quadratic features let the classifier see shapes, not just means
    X = np.hstack([X, X ** 2])
    y = np.r_[np.zeros(n), np.ones(n)]
    p = cross_val_predict(LogisticRegression(max_iter=2000), X, y, cv=5,
                          method="predict_proba")[:, 1]
    return roc_auc_score(y, p)


def mean_ks(real, fake):
    return float(np.mean([ks_2samp(real[c], fake[c]).statistic for c in X_COLS]))


def cluster_coverage(fake: pd.DataFrame, clus, real_share):
    lab = clus["kmeans"].predict(clus["scaler"].transform(fake[ACTIVITY_FEATURES]))
    share = np.bincount(lab, minlength=len(real_share)) / len(lab)
    tvd = 0.5 * np.abs(share - real_share).sum()   # total variation distance
    covered = int((share >= 0.5 * real_share).sum())
    return share, tvd, covered


def tstr_auc(train: pd.DataFrame, test: pd.DataFrame) -> float:
    if train[TARGET].nunique() < 2:
        return 0.5
    sc = StandardScaler().fit(train[X_COLS])
    m = LogisticRegression(max_iter=2000).fit(sc.transform(train[X_COLS]), train[TARGET])
    return roc_auc_score(test[TARGET], m.predict_proba(sc.transform(test[X_COLS]))[:, 1])


def privacy(fake_s, train_s, test_s, seed=0):
    """DCR and a simple membership-inference attack (all in z-score space)."""
    nn_train = NearestNeighbors(n_neighbors=1).fit(train_s)
    dcr_fake = nn_train.kneighbors(fake_s)[0].ravel()
    dcr_holdout = nn_train.kneighbors(test_s)[0].ravel()  # what "normal" closeness looks like
    # attack: real records closer to some synthetic record = "was in training"?
    nn_fake = NearestNeighbors(n_neighbors=1).fit(fake_s)
    rng = np.random.default_rng(seed)
    tr = train_s[rng.choice(len(train_s), len(test_s), replace=False)]
    d_in, d_out = nn_fake.kneighbors(tr)[0].ravel(), nn_fake.kneighbors(test_s)[0].ravel()
    mia = roc_auc_score(np.r_[np.ones(len(d_in)), np.zeros(len(d_out))], -np.r_[d_in, d_out])
    return {"dcr_fake_median": float(np.median(dcr_fake)),
            "dcr_holdout_median": float(np.median(dcr_holdout)),
            "share_fake_closer_than_5pct_holdout":
                float((dcr_fake < np.percentile(dcr_holdout, 5)).mean()),
            "exact_copies": int((dcr_fake < 1e-6).sum()),
            "membership_inference_auc": float(mia)}


def evaluate(name, fake_s, scaler, real_train, real_test, train_s, test_s, clus, real_share, seed):
    fake_s = np.asarray(fake_s, dtype=np.float64)
    fake = to_table(fake_s, scaler)
    share, tvd, covered = cluster_coverage(fake, clus, real_share)
    out = {"model": name, "seed": seed,
           "c2st_auc": c2st_auc(real_train, fake, seed),
           "mean_ks": mean_ks(real_train, fake),
           "cluster_tvd": tvd, "clusters_covered": covered,
           "std_ratio": float((fake_s.std(0) / train_s.std(0)).mean()),
           "tstr_auc": tstr_auc(fake, real_test),
           **privacy(fake_s, train_s, test_s, seed)}
    return out, fake, share


def main():
    df = load_features()
    clus = joblib.load(MODELS_DIR / "clusterer.joblib")
    names = clus["names"]
    k = len(names)

    real_train, real_test = train_test_split(df[COLS + ["code_module"]], test_size=0.2,
                                             random_state=SEED, stratify=df[TARGET])
    scaler = StandardScaler().fit(real_train[COLS])
    train_s = scaler.transform(real_train[COLS])
    test_s = scaler.transform(real_test[COLS])
    real_lab = clus["kmeans"].predict(clus["scaler"].transform(real_train[ACTIVITY_FEATURES]))
    real_share = np.bincount(real_lab, minlength=k) / len(real_lab)
    n = len(real_train)

    trtr = tstr_auc(real_train, real_test)  # baseline: train real, test real
    print("TRTR AUC", round(trtr, 3))

    # ---- beta sweep ------------------------------------------------------
    sweep = []
    for beta in BETAS:
        for s in SEEDS:
            m, recon, kl = train_vae(train_s, beta=beta, seed=s)
            with torch.no_grad():
                fs = m.sample(n).numpy()
            fake = to_table(fs, scaler)
            sweep.append({"beta": beta, "seed": s, "recon_mse": recon, "kl": kl,
                          "c2st_auc": c2st_auc(real_train, fake, s),
                          "tstr_auc": tstr_auc(fake, real_test)})
        print("beta", beta, "done")
    sweep = pd.DataFrame(sweep)
    sw = sweep.groupby("beta").agg(["mean", "std"])
    fig, axes = plt.subplots(1, 3, figsize=(11, 3))
    for ax, col, title in zip(axes, ["recon_mse", "kl", "c2st_auc"],
                              ["reconstruction error", "KL divergence", "C2ST AUC (0.5 = ideal)"]):
        ax.errorbar(sw.index, sw[(col, "mean")], yerr=sw[(col, "std")], marker="o", capsize=3)
        ax.set_xscale("log")
        ax.set_xlabel("beta")
        ax.set_title(title)
    save_fig("s2_beta_sweep")
    sw.columns = [f"{a}_{b}" for a, b in sw.columns]
    sw = sw.drop(columns=["seed_mean", "seed_std"])

    # ---- main comparison: VAE (beta=1) vs WGAN-GP, 5 seeds --------------
    rows, shares, keep = [], {"VAE": [], "WGAN-GP": []}, {}
    for s in SEEDS:
        vae, _, _ = train_vae(train_s, beta=1.0, seed=s)
        with torch.no_grad():
            fs = vae.sample(n).numpy()
        r, fake_v, sh = evaluate("VAE", fs, scaler, real_train, real_test, train_s, test_s,
                                 clus, real_share, s)
        rows.append(r)
        shares["VAE"].append(sh)

        gan = train_wgan(train_s, seed=s)
        with torch.no_grad():
            fs = gan(torch.randn(n, gan.z_dim)).numpy()
        r, fake_g, sh = evaluate("WGAN-GP", fs, scaler, real_train, real_test, train_s,
                                 test_s, clus, real_share, s)
        rows.append(r)
        shares["WGAN-GP"].append(sh)
        if s == SEEDS[0]:
            keep = {"vae": vae, "fake_v": fake_v, "fake_g": fake_g}
        print("seed", s, "done")
    res = pd.DataFrame(rows)
    summary = {m: {c: mean_std(g[c]) for c in res.columns if c not in ("model", "seed")}
               for m, g in res.groupby("model")}
    for m in summary:
        print(m, summary[m])

    # ---- figures -----------------------------------------------------------
    vae, fake_v, fake_g = keep["vae"], keep["fake_v"], keep["fake_g"]
    with torch.no_grad():
        mu, _ = vae.encode(torch.tensor(train_s, dtype=torch.float32))
    mu = mu.numpy()
    plt.figure(figsize=(5.5, 4.5))
    sub = np.random.default_rng(SEED).choice(len(mu), 5000, replace=False)
    for c in range(k):
        m = real_lab[sub] == c
        plt.scatter(mu[sub][m, 0], mu[sub][m, 1], s=3, color=PALETTE[c], label=names[c])
    # interpolation: a typical "Ghost" -> a typical "Steady high-engagement" student
    ghost = [c for c in names if names[c].startswith("Ghost")][0]
    steady = [c for c in names if names[c].startswith("Steady")][0]
    a = np.median(mu[real_lab == ghost], 0)
    b = np.median(mu[real_lab == steady], 0)
    path = np.array([a + t * (b - a) for t in np.linspace(0, 1, 7)])
    plt.plot(path[:, 0], path[:, 1], "k-o", ms=4, label="interpolation")
    plt.legend(markerscale=4, fontsize=7)
    plt.title("VAE latent space (coloured by Stage 1 cluster)")
    save_fig("s2_vae_latent")
    with torch.no_grad():
        dec = vae.dec(torch.tensor(path, dtype=torch.float32)).numpy()
    interp = to_table(dec, scaler)
    interp["clicks"] = np.expm1(interp["log_clicks"]).round()
    interp.insert(0, "t", np.linspace(0, 1, 7).round(2))
    interp = interp[["t", "clicks", "active_days", "first_active_day", "forum_share",
                     "quiz_share", "early_score", TARGET]].round(2)
    print(interp.to_string(index=False))

    fig, axes = plt.subplots(2, 4, figsize=(12, 5))
    for ax, col in zip(axes.ravel(), X_COLS):
        bins = np.histogram_bin_edges(real_train[col], 40)
        ax.hist(real_train[col], bins=bins, alpha=0.5, density=True, label="real", color="k")
        ax.hist(fake_v[col], bins=bins, histtype="step", density=True, label="VAE", lw=1.5)
        ax.hist(fake_g[col], bins=bins, histtype="step", density=True, label="WGAN-GP", lw=1.5)
        ax.set_title(col)
    axes[0, 0].legend(fontsize=7)
    save_fig("s2_real_vs_synthetic")

    plt.figure(figsize=(7, 3))
    w = 0.27
    xs = np.arange(k)
    plt.bar(xs - w, real_share, w, label="real", color="k")
    for i, mname in enumerate(["VAE", "WGAN-GP"]):
        sh = np.array(shares[mname])
        plt.bar(xs + i * w, sh.mean(0), w, yerr=sh.std(0, ddof=1), label=mname, capsize=2)
    plt.xticks(xs, [names[c].split(" (")[0] for c in range(k)], rotation=15, fontsize=7)
    plt.ylabel("share of records")
    plt.title("Mode-collapse test: are all behaviour clusters generated?")
    plt.legend()
    save_fig("s2_mode_collapse")

    save_json({"trtr_auc": trtr, "summary": summary,
               "beta_sweep": sw.round(4).reset_index().to_dict(orient="records"),
               "runs": res.round(4).to_dict(orient="records"),
               "interpolation": interp.to_dict(orient="records"),
               "real_cluster_share": real_share,
               "cluster_share_vae": np.array(shares["VAE"]).mean(0),
               "cluster_share_gan": np.array(shares["WGAN-GP"]).mean(0)}, "stage2")
    print(sw.round(3).to_string())


if __name__ == "__main__":
    main()

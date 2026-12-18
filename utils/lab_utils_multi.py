
import numpy as np
import matplotlib.pyplot as plt
 
dlc = dict(dlblue='#0096ff', dlorange='#FF9300', dldarkred='#C00000',
           dlmagenta='#FF40FF', dlpurple='#7030A0')
 
 
# Данные
def load_house_data(m=100, seed=1):
    rng = np.random.default_rng(seed)
    size = np.clip(rng.normal(1420, 410, m), 500, 3200).round()
    bedrooms = np.clip(np.round(2 + (size - 1000) / 700 + rng.normal(0, 0.6, m)), 1, 5)
    floors = rng.choice([1.0, 2.0], m)
    age = np.clip(rng.gamma(2.0, 18, m), 1, 100).round()
    price = (0.18 * size + 5 * bedrooms + 10 * floors - 0.9 * age + 40
             + rng.normal(0, 20, m))
    price = np.clip(price, 50, None)
    X = np.column_stack([size, bedrooms, floors, age]).astype(float)
    return X, price.astype(float)
 
 

# Эталонные реализации 

def ref_compute_cost(X, y, w, b):
    m = X.shape[0]
    err = X @ w + b - y
    return float(np.sum(err ** 2) / (2 * m))
 
 
def ref_compute_gradient(X, y, w, b):
    m = X.shape[0]
    err = X @ w + b - y
    dj_dw = X.T @ err / m
    dj_db = np.sum(err) / m
    return dj_db, dj_dw
 
 
def run_gradient_descent(X, y, iterations, alpha, verbose=True):

    n = X.shape[1]
    w, b = np.zeros(n), 0.0
    hist = {'iter': [], 'cost': [], 'w': [], 'b': [], 'dj_dw': [], 'dj_db': []}
    step = max(iterations // 10, 1)
    if verbose:
        head = "Iteration Cost       " + " ".join(f"w{j:<8d}" for j in range(n)) + \
               "b         " + " ".join(f"djdw{j:<5d}" for j in range(n)) + "djdb"
        print(head)
    with np.errstate(all='ignore'):
        for i in range(iterations):
            dj_db, dj_dw = ref_compute_gradient(X, y, w, b)
            cost = ref_compute_cost(X, y, w, b)
            hist['iter'].append(i); hist['cost'].append(cost)
            hist['w'].append(w.copy()); hist['b'].append(b)
            hist['dj_dw'].append(dj_dw.copy()); hist['dj_db'].append(dj_db)
            if verbose and i % step == 0:
                print(f"{i:9d} {cost:9.5e} " + " ".join(f"{v:8.1e}" for v in w) +
                      f" {b:8.1e} " + " ".join(f"{v:8.1e}" for v in dj_dw) +
                      f" {dj_db:8.1e}")
            if not np.isfinite(cost):
                if verbose:
                    print(f"Расходимость: cost = {cost} на итерации {i}. Остановка.")
                break
            w = w - alpha * dj_dw
            b = b - alpha * dj_db
    if verbose:
        print(f"w,b found by gradient descent: w: {np.round(w, 2)}, b: {b:0.2f}")
    return w, b, hist
 

# Графики

def plot_cost_i_w(X, y, hist):
    cost = np.array(hist['cost'], dtype=float)
    ws = np.array(hist['w'])
    fig, ax = plt.subplots(1, 2, figsize=(12, 3))
    ax[0].plot(hist['iter'], cost)
    ax[0].set_title("Cost vs Iteration"); ax[0].set_xlabel("iteration"); ax[0].set_ylabel("Cost")
 
    w_fix, b_fix = ws[-1].copy(), hist['b'][-1]
    w0s = ws[:, 0]
    lo, hi = np.nanmin(w0s), np.nanmax(w0s)
    pad = max(hi - lo, 1e-9) * 0.5
    grid = np.linspace(lo - pad, hi + pad, 200)
    curve = []
    for g in grid:
        wt = w_fix.copy(); wt[0] = g
        curve.append(ref_compute_cost(X, y, wt, b_fix))
    ax[1].plot(grid, curve)
    ax[1].plot(w0s, cost, color=dlc['dlorange'])
    ax[1].set_title("Cost vs w[0]"); ax[1].set_xlabel("w[0]"); ax[1].set_ylabel("Cost")
    plt.tight_layout(); plt.show()
 
 
def norm_plot(ax, data):
    data = np.asarray(data)
    ax.hist(data, bins=20, color=dlc['dlblue'])
    mu, sd = data.mean(), data.std()
    if sd == 0:
        return
    xs = np.linspace(data.min() - sd, data.max() + sd, 200)
    pdf = np.exp(-0.5 * ((xs - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
    ax2 = ax.twinx()
    ax2.plot(xs, pdf, color=dlc['dlorange']); ax2.set_yticks([])
 
 
def _contour(ax, X, y, title):
    Xb = np.column_stack([X, np.ones(len(X))])
    sol, *_ = np.linalg.lstsq(Xb, y, rcond=None)
    w_opt, b_opt = sol[:-1], sol[-1]
    j_min = ref_compute_cost(X, y, w_opt, b_opt)
    c = 3000.0
    d = [3 * np.sqrt(2 * c / np.mean(X[:, j] ** 2)) for j in (0, 1)]
    g0 = np.linspace(w_opt[0] - d[0], w_opt[0] + d[0], 80)
    g1 = np.linspace(w_opt[1] - d[1], w_opt[1] + d[1], 80)
    Z = np.zeros((80, 80))
    for i, a in enumerate(g0):
        for k, bb in enumerate(g1):
            wt = w_opt.copy(); wt[0], wt[1] = a, bb
            Z[k, i] = ref_compute_cost(X, y, wt, b_opt)
    ax.contour(g0, g1, Z, levels=j_min + np.array([50, 200, 500, 1000, 2000, 3000]),
               colors=dlc['dlblue'])
    ax.set_xlabel("w[0]"); ax.set_ylabel("w[1]"); ax.set_title(title)
    ax.set_aspect('equal', adjustable='datalim')
 
 
def plt_equal_scale(X_train, X_norm, y_train):
    """Контуры cost для сырых и нормализованных признаков (одинаковый масштаб осей)."""
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    _contour(ax[0], X_train, y_train, "Unnormalized, J(w,b) vs w[0],w[1]")
    _contour(ax[1], X_norm, y_train, "Normalized, J(w,b) vs w[0],w[1]")
    fig.suptitle("Cost contour with equal scale")
    plt.tight_layout(); plt.show()
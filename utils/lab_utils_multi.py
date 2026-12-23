import numpy as np
import matplotlib.pyplot as plt
import copy
import math

np.seterr(all="ignore")

dlc = dict(dlblue="#0096ff", dlorange="#FF9300")


# Данные
def load_house_data():
    """Делаем похожий на лабу датасет: 100 домов, 4 признака.
    X: size(sqft), bedrooms, floors, age.  y: цена в тысячах долларов."""
    m = 100
    rng = np.random.default_rng(1)
    size = np.clip(rng.normal(1420, 410, m), 500, 3200).round()
    bedrooms = np.clip(np.round(2 + (size - 1000) / 700 + rng.normal(0, 0.6, m)), 1, 5)
    floors = rng.choice([1.0, 2.0], m)
    age = np.clip(rng.gamma(2.0, 18, m), 1, 100).round()
    price = (
        0.18 * size + 5 * bedrooms + 10 * floors - 0.9 * age + 40 + rng.normal(0, 20, m)
    )
    price = np.clip(price, 50, None)
    X = np.column_stack([size, bedrooms, floors, age])
    return X, price


def cost_loop(X, y, w, b):
    m = X.shape[0]
    cost = 0.0
    for i in range(m):
        f_wb_i = np.dot(X[i], w) + b
        cost = cost + (f_wb_i - y[i]) ** 2
    cost = cost / (2 * m)
    return cost


def gradient_loop(X, y, w, b):
    m, n = X.shape
    dj_dw = np.zeros((n,))
    dj_db = 0.0
    for i in range(m):
        err = (np.dot(X[i], w) + b) - y[i]
        for j in range(n):
            dj_dw[j] = dj_dw[j] + err * X[i, j]
        dj_db = dj_db + err
    dj_dw = dj_dw / m
    dj_db = dj_db / m
    return dj_db, dj_dw

def zscore_normalize_features(X):
    return (X - np.mean(X, axis=0)) / np.std(X, axis=0)

# ------------------------------------------------------------
# Градиентный спуск
# ------------------------------------------------------------
def run_gradient_descent(X, y, iterations, alpha, verbose=True):
    """Градиентный спуск, старт с w=0, b=0.
    Возвращает w, b и hist (словарь: hist['cost'] - список cost, hist['w'], hist['b']).
    """
    n = X.shape[1]
    w = np.zeros(n)
    b = 0.0
    hist = {"cost": [], "w": [], "b": []}

    for i in range(iterations):
        dj_db, dj_dw = gradient_loop(X, y, w, b)
        cost = cost_loop(X, y, w, b)

        hist["cost"].append(cost)
        hist["w"].append(copy.deepcopy(w))
        hist["b"].append(b)

        if verbose and i % math.ceil(iterations / 10) == 0:
            print(f"Iteration {i:4d}: Cost {cost:12.2f}   dj_dw[0] {dj_dw[0]:10.2e}")

        if not np.isfinite(cost):  # расходится - дальше нет смысла
            print("cost стал inf/nan - alpha слишком большой, останавливаемся")
            break

        w = w - alpha * dj_dw
        b = b - alpha * dj_db

    if verbose:
        print(f"b,w found by gradient descent: {b:0.2f},{w}")
    return w, b, hist

def run_gradient_descent_feng(X, y, iterations, alpha):
    m, n = X.shape
    w, b = np.zeros(n), 0.0
    for i in range(iterations):
        err = X @ w + b - y
        w = w - alpha * (X.T @ err) / m
        b = b - alpha * err.sum() / m
        if i % max(1, iterations // 10) == 0:
            cost = np.sum((X @ w + b - y) ** 2) / (2 * m)
            print(f"Iteration {i:9d}, Cost: {cost:0.5e}")
    print(f"w,b found by gradient descent: w: {w}, b: {b:0.4f}")
    return w, b

# ------------------------------------------------------------
# Графики
# ------------------------------------------------------------
def plot_cost_i_w(X, y, hist):
    """Слева cost по итерациям, справа cost как функция w[0] и путь спуска."""
    cost = hist["cost"]
    w_all = hist["w"]
    w_last = w_all[-1]
    b_last = hist["b"][-1]

    # значения w[0] на всех итерациях
    w0_values = [w[0] for w in w_all]
    w0_min = min(w0_values)
    w0_max = max(w0_values)
    pad = (w0_max - w0_min) * 0.5 + 1e-9

    # парабола: меняем только w[0], остальное фиксируем
    grid = np.linspace(-1.0, 1.5, 200)
    curve = []
    for g in grid:
        w_tmp = copy.deepcopy(w_last)
        w_tmp[0] = g
        curve.append(cost_loop(X, y, w_tmp, b_last))

    fig, (ax1, ax2) = plt.subplots(1, 2, constrained_layout=True, figsize=(12, 4))
    ax1.plot(cost)
    ax1.set_title("Cost vs iteration")
    ax1.set_xlabel("iteration")
    ax1.set_ylabel("Cost")

    ax2.plot(grid, curve, color=dlc["dlblue"])
    ax2.plot(w0_values, cost, color=dlc["dlorange"])
    ax2.set_title("Cost vs w[0]")
    ax2.set_xlabel("w[0]")
    ax2.set_ylabel("Cost")
    plt.show()


def norm_plot(ax, data):
    """Гистограмма признака и кривая нормального распределения."""
    mu = np.mean(data)
    sigma = np.std(data)
    counts, edges, _ = ax.hist(data, bins=20, color=dlc["dlblue"])
    bin_width = edges[1] - edges[0]

    x = np.linspace(min(data) - sigma, max(data) + sigma, 100)
    pdf = np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
    ax.plot(
        x, pdf * len(data) * bin_width, color=dlc["dlorange"]
    )  # масштабируем под гистограмму


def plt_equal_scale(X_train, X_norm, y_train):
    """Контуры cost по w[0] и w[1] до и после нормализации (оси одного масштаба)."""
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for k, (X, title) in enumerate([(X_train, "Unnormalized"), (X_norm, "Normalized")]):
        # оптимум находим готовым решением, чтобы центрировать график
        Xb = np.column_stack([X, np.ones(len(X))])
        sol = np.linalg.lstsq(Xb, y_train, rcond=None)[0]
        w_opt = sol[:-1]
        b_opt = sol[-1]
        j_min = cost_loop(X, y_train, w_opt, b_opt)

        # ширина сетки зависит от масштаба признаков
        d0 = 3 * np.sqrt(6000 / np.mean(X[:, 0] ** 2))
        d1 = 3 * np.sqrt(6000 / np.mean(X[:, 1] ** 2))
        g0 = np.linspace(w_opt[0] - d0, w_opt[0] + d0, 50)
        g1 = np.linspace(w_opt[1] - d1, w_opt[1] + d1, 50)

        Z = np.zeros((50, 50))
        for i in range(50):
            for j in range(50):
                w_tmp = copy.deepcopy(w_opt)
                w_tmp[0] = g0[i]
                w_tmp[1] = g1[j]
                Z[j, i] = cost_loop(X, y_train, w_tmp, b_opt)

        ax[k].contour(
            g0,
            g1,
            Z,
            levels=j_min + np.array([50, 200, 500, 1000, 2000, 3000]),
            colors=dlc["dlblue"],
        )
        ax[k].set_title(title + ", J(w,b) vs w[0], w[1]")
        ax[k].set_xlabel("w[0]")
        ax[k].set_ylabel("w[1]")
        ax[k].set_aspect("equal", adjustable="datalim")
    plt.show()


def check_gradient(fn):
    X, y = load_house_data()
    w_test = np.array([0.1, -2.0, 3.0, -0.5])
    b_test = 1.0

    result = fn(X, y, w_test, b_test)
    if result is None:
        print("❌ compute_gradient: функция ничего не вернула")
        return
    dj_dw, dj_db = result
    exp_db, exp_dw = gradient_loop(X, y, w_test, b_test)
    dj_dw = np.asarray(dj_dw)
    ok_dw = dj_dw.shape == (X.shape[1],) and np.allclose(dj_dw, exp_dw)
    ok_db = np.all(np.isclose(dj_db, exp_db))
    if ok_dw and ok_db:
        print("✅ compute_gradient")
    else:
        print("❌ compute_gradient: не совпало")
        print("dj_dw:", dj_dw, "shape:", np.shape(dj_dw))
        print("exp_dw:", exp_dw, "shape:", np.shape(exp_dw))
        print("dj_db:", dj_db, "exp_db:", exp_db)


def check_gd(fn):
    X, y = load_house_data()
    X_n = (X - X.mean(axis=0)) / X.std(axis=0)
    w, b, J_hist = fn(X_n, y, np.zeros(4), 0.0, 0.1, 50)
    w_exp, b_exp, _ = run_gradient_descent(X_n, y, 50, 0.1, verbose=False)
    if np.allclose(w, w_exp) and np.isclose(b, b_exp) and len(J_hist) == 50:
        print("✅ my_gradient_descent")
    else:
        print("❌ my_gradient_descent: w, b не совпали или J_hist не из 50 значений")

def _report(ok, name, msg=""):
    if ok:
        print(f"✅ {name}")
    else:
        print(f"❌ {name}: {msg}")
    return ok

def check_zscore(fn):
    X, _ = load_house_data()
    try:
        Xn, mu, sigma = fn(X)
        ok = (
            np.allclose(Xn.mean(0), 0, atol=1e-8)
            and np.allclose(Xn.std(0), 1)
            and np.allclose(mu, X.mean(0))
            and np.allclose(sigma, X.std(0))
        )
    except Exception as e:
        return _report(False, "zscore_normalize_features", f"ошибка: {e!r}")
    return _report(
        ok,
        "zscore_normalize_features",
        "mean != 0, std != 1 или неверные mu/sigma (axis=0!)",
    )


def check_minmax(fn):
    X, _ = load_house_data()
    X_s, x_min, x_max = fn(X)
    if np.allclose(X_s.min(axis=0), 0) and np.allclose(X_s.max(axis=0), 1):
        print("✅ minmax_normalize")
    else:
        print("❌ minmax_normalize: каждый признак должен быть в диапазоне [0, 1]")

def check_mean_norm(fn):
    X, _ = load_house_data()
    X_m, mu, rng_ = fn(X)
    if np.allclose(X_m.mean(axis=0), 0, atol=1e-8) and np.allclose(np.ptp(X_m, axis=0), 1):
        print("✅ mean_normalize")
    else:
        print("❌ mean_normalize: mean должен быть 0, а max-min равно 1")

def check_predict(fn):
    X, y = load_house_data()
    mu = X.mean(axis=0)
    sigma = X.std(axis=0)
    w, b, _ = run_gradient_descent((X - mu) / sigma, y, 500, 0.1, verbose=False)
    x_new = np.array([1200., 3., 1., 40.])
    expected = np.dot((x_new - mu) / sigma, w) + b
    result = fn(x_new, w, b, mu, sigma)
    if result is not None and np.isclose(result, expected):
        print("✅ predict")
    else:
        print("❌ predict: сначала нормализуй x_new через mu и sigma из обучающей выборки")




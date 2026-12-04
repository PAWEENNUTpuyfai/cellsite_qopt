import numpy as np


def plot_network(net, problem, solutions, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    isd = net.typical_isd()
    for s in net.sectors:
        a = np.radians(s.azimuth_deg)
        ax.annotate("", (s.x + 0.3 * isd * np.sin(a), s.y + 0.3 * isd * np.cos(a)), (s.x, s.y),
                    arrowprops=dict(arrowstyle="->", color=f"C{s.idx % 10}", lw=1.5))
        ax.text(s.x + 0.33 * isd * np.sin(a), s.y + 0.33 * isd * np.cos(a), str(s.idx),
                color=f"C{s.idx % 10}", fontsize=8)
    xy = net.site_xy()
    ax.plot(xy[:, 0], xy[:, 1], "k^", ms=10, label="site")
    tp = net.test_points
    ax.scatter(tp[:, 0], tp[:, 1], c=[f"C{k % 10}" for k in net.serving], s=18, label="test point (color = serving sector)")
    ref = solutions.get("brute_force") or solutions.get("milp")
    if ref is not None and ref.choice is not None:
        dbm = 10 * np.log10(problem.levels_w[np.array(ref.choice)] * 1000 + 1e-30)
        title = "optimum: " + ", ".join(f"{i}:{d:.0f}" for i, d in enumerate(dbm)) + " dBm"
    else:
        title = "network"
    ax.set_title(title, fontsize=9)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m, east)")
    ax.set_ylabel("y (m, north)")
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)

from .sites import SITE_SOURCES, Network, Sector, build_sites
from .test_points import TEST_POINT_MODES, place_test_points


def build_network(cfg):
    net = build_sites(cfg)
    place_test_points(net, cfg["network"].get("test_points") or {}, seed=cfg["experiment"]["seed"])
    return net

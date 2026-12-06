"""Functional, numerical and reproducibility tests for certified PageRank."""
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from common.config import Config, ConfigError
from common.logging_utils import get_logger, setup_logging
from common.results_io import ResultsWriter
from common.seeds import SeedManager
from common.timing import Timer
from prcert.certificate import RankCertifier
from prcert.graphs import GraphData, GraphFactory
from prcert.metrics import (first_iter_below, first_iter_stably_true, first_iter_true,
                            kendall, l1_distance, top_k_overlap)
from prcert.operator import GoogleOperator, TransitionModel, build_vectors
from prcert.perturbation import EdgePerturber
from prcert.reference import ReferenceSolver
from prcert.runner import ExperimentRunner, validate_pagerank_config
from prcert.solver import PowerIterationSolver


ROOT = Path(__file__).resolve().parents[2]


def toy_operator(alpha=0.85):
    graph = GraphFactory(np.random.default_rng(42)).build({"name": "toy", "type": "toy_dangling"})
    model = TransitionModel(graph.W)
    v = np.ones(4) / 4
    return graph, GoogleOperator(model, alpha, v, v)


def small_config():
    return {"dense_max_n": 50, "gmres": {"atol": 1e-13, "comparison_eps1": 1e-8, "restart": 30, "maxiter": 200},
            "arnoldi": {"tol": 1e-10, "maxiter": 3000, "max_n": 100, "eigenvalue_tol": 1e-7}}


def test_timer_and_logging():
    setup_logging("DEBUG")
    assert get_logger("test.timer").name == "test.timer"
    with Timer() as timer:
        sum(range(500))
    assert timer.seconds >= 0
    with pytest.raises(RuntimeError):
        _ = Timer().seconds
    with pytest.raises(ValueError):
        setup_logging("silly")


def test_config_yaml_get_validate_and_copy(tmp_path):
    p = tmp_path / "settings.yaml"
    p.write_text("experiment:\n  name: example\nvalue: 3\n", encoding="utf-8")
    conf = Config.from_yaml(p)
    assert conf.get("experiment.name") == "example"
    assert conf.get("experiment.unknown", 8) == 8
    with pytest.raises(ConfigError, match="Missing required"):
        conf.get("experiment.unknown")
    conf.validate({"value": lambda z: z > 0})
    with pytest.raises(ConfigError, match="Invalid"):
        conf.validate({"value": lambda z: z < 0})
    snapshot = conf.to_dict()
    snapshot["value"] = 0
    assert conf.get("value") == 3
    with pytest.raises(ConfigError):
        Config([])
    with pytest.raises(ConfigError):
        Config.from_yaml(tmp_path / "missing.yaml")


def test_seed_manager_reproduces_and_separates_streams():
    manager = SeedManager(2026)
    a = manager.rng("graph").integers(0, 100000, 10)
    b = SeedManager(2026).rng("graph").integers(0, 100000, 10)
    c = manager.rng("solver").integers(0, 100000, 10)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    with pytest.raises(ValueError):
        SeedManager(-1)
    with pytest.raises(ValueError):
        manager.rng("")


def test_results_writer_names_and_metadata(tmp_path):
    writer = ResultsWriter(tmp_path, "results", "trial")
    assert writer.save_table("summary", pd.DataFrame({"x": [1]})).name == "trial_summary.csv"
    assert writer.save_history("toy", pd.DataFrame({"x": [1]})).parent.name == "histories"
    fig, ax = plt.subplots()
    ax.plot([0, 1], [1, 0])
    assert writer.save_figure("curve", fig, 90).exists()
    plt.close(fig)
    cfg, env = writer.write_metadata(Config({"a": 1}))
    assert cfg.exists() and env.exists()
    assert "numpy" in json.loads(env.read_text(encoding="utf-8"))
    with pytest.raises(ValueError):
        ResultsWriter(tmp_path, "results", "../../escape")


def test_transition_columns_with_dangling_and_basis_vector():
    graph, op = toy_operator()
    model = op.model
    assert model.n_dangling == 1 and model.nnz == 4
    assert model.column_sum_error() == 0
    P = op.dense_P()
    np.testing.assert_allclose(P.sum(axis=0), np.ones(4))
    np.testing.assert_allclose(P[:, 0], [0, 0.5, 0.5, 0])
    np.testing.assert_allclose(P[:, 3], np.ones(4) / 4)
    np.testing.assert_allclose(op.transition(np.eye(4)[:, 1]), P[:, 1])
    assert graph.W[0, 1] == 1 and graph.W[1, 0] == 0


def test_implicit_google_apply_system_and_linearity_any_mass():
    _, op = toy_operator()
    rng = np.random.default_rng(4)
    x, y = rng.normal(size=4), rng.normal(size=4)
    G = .85 * op.dense_P() + .15 * np.outer(op.v, np.ones(4))
    np.testing.assert_allclose(op.apply(x), G @ x, atol=1e-14)
    np.testing.assert_allclose(op.apply(2*x - y), 2*op.apply(x) - op.apply(y), atol=1e-14)
    np.testing.assert_allclose(op.system_apply(x), (np.eye(4) - .85*op.dense_P()) @ x)
    np.testing.assert_allclose(op.as_linear_operator() @ x, G @ x)
    assert op.matvecs == 5 and op.system_matvecs == 1
    with pytest.raises(ValueError):
        op.apply(np.zeros(3))


def test_toy_known_answer_from_lecture_and_probability():
    _, op = toy_operator()
    x = np.linalg.solve(np.eye(4) - .85*op.dense_P(), op.rhs())
    np.testing.assert_allclose(x, [0.3693, 0.2046, 0.3785, 0.0476], atol=5e-5)
    np.testing.assert_allclose(x.sum(), 1, atol=1e-14)
    assert np.min(x) > 0


def test_personalization_and_dangling_distributions():
    v, u = build_vectors(4, {"personalization": {"type": "focused", "node": 2, "eta": .9},
                             "dangling_distribution": "personalization"})
    np.testing.assert_allclose(v, [.025, .025, .925, .025])
    np.testing.assert_array_equal(v, u)
    v2, u2 = build_vectors(4, {"personalization": {"type": "uniform"},
                               "dangling_distribution": "uniform"})
    np.testing.assert_allclose(v2, u2)
    with pytest.raises(ValueError):
        build_vectors(4, {"personalization": {"type": "focused", "node": 5, "eta": .95},
                          "dangling_distribution": "uniform"})


@pytest.mark.parametrize("alpha", [0.5, 0.85, 0.99])
@pytest.mark.parametrize("rule", ["l1_pair", "linf"])
def test_certificate_sound_and_error_bound_through_power_iteration(alpha, rule):
    _, op = toy_operator(alpha)
    cert = RankCertifier(alpha, 2, rule)
    exact = np.linalg.solve(np.eye(4) - alpha * op.dense_P(), op.rhs())
    x = np.ones(4) / 4
    exact_order = cert.leading_order(exact)[:2]
    for _ in range(90):
        r = op.rhs() - op.system_apply(x)
        bound = np.linalg.norm(r, 1) / (1 - alpha)
        result = cert.assess(x, np.linalg.norm(r, 1))
        assert result.err_bound == pytest.approx(bound)
        assert np.linalg.norm(x - exact, 1) <= bound + 1e-13
        if result.topk_certified:
            np.testing.assert_array_equal(cert.leading_order(x)[:2], exact_order)
        x = op.apply(x)


def test_pair_threshold_strictness_and_tie_break():
    pair = RankCertifier(.5, 1, "l1_pair")
    coordinate = RankCertifier(.5, 1, "linf")
    scores = np.array([.50, .41, .09])
    # r1=.03 -> E=.06, between score gap .09 and 2E=.12.
    assert pair.assess(scores, .03).topk_certified
    assert not coordinate.assess(scores, .03).topk_certified
    assert not pair.assess([.5, .5, 0.], 0).topk_certified
    np.testing.assert_array_equal(pair.leading_order([1., 1., 0.]), [0, 1])
    assert RankCertifier(.85, 1, "l1_pair").assess([1.], 0).topk_certified
    with pytest.raises(ValueError):
        RankCertifier(.85, 0, "l1_pair")
    with pytest.raises(ValueError):
        pair.error_bound(-1)


def test_power_iteration_returns_residual_for_same_iterate():
    _, op = toy_operator(.85)
    cert = RankCertifier(.85, 2, "l1_pair")
    solver = PowerIterationSolver(op, cert, 1e-12, 150, False)
    result = solver.run(np.ones(4)/4)
    assert result.converged and result.history.iloc[-1].topk_certified
    assert result.matvecs == result.iterations + 1
    expected_r = np.linalg.norm(op.rhs() - op.system_apply(result.x), 1)
    assert result.history.iloc[-1].residual_l1 == pytest.approx(expected_r, abs=1e-15)
    np.testing.assert_allclose(result.x.sum(), 1, atol=1e-14)
    assert result.history.iloc[-1].min_entry > 0
    with pytest.raises(ValueError):
        solver.run(np.zeros(4))


def test_power_iteration_renormalize_option():
    _, op = toy_operator()
    cert = RankCertifier(.85, 2, "l1_pair")
    x = PowerIterationSolver(op, cert, 1e-10, 200, True).run(np.ones(4)/4)
    np.testing.assert_allclose(x.x.sum(), 1, atol=1e-15)
    assert x.converged


def test_dense_gmres_arnoldi_and_power_agree_on_random_graph():
    graph = GraphFactory(np.random.default_rng(2)).build({"name": "rand", "type": "random", "n": 24, "p": .15})
    model = TransitionModel(graph.W)
    v = np.ones(24) / 24
    op = GoogleOperator(model, .85, v, v)
    reference = ReferenceSolver(op, small_config(), np.random.default_rng(6))
    dense, gmres_result, arnoldi = reference.dense(), reference.gmres(), reference.arnoldi()
    power = PowerIterationSolver(op, RankCertifier(.85, 3, "l1_pair"), 1e-12, 500, False).run(v)
    assert power.converged
    for other in (gmres_result.x, arnoldi.x, power.x):
        np.testing.assert_allclose(other, dense.x, atol=3e-10)
    assert dense.matvecs == 24
    assert gmres_result.matvecs > 0 and arnoldi.matvecs > 0
    assert abs(arnoldi.eigenvalue - 1) < 1e-7
    assert reference.truth_error_bound(op, dense.x) < 1e-11


def test_ground_truth_selects_dense_or_gmres():
    _, toy = toy_operator()
    assert ReferenceSolver(toy, small_config(), np.random.default_rng(4)).ground_truth().method == "dense"
    cfg = small_config()
    cfg["dense_max_n"] = 3
    assert ReferenceSolver(toy, cfg, np.random.default_rng(4)).ground_truth().method == "gmres"
    with pytest.raises(ValueError):
        ReferenceSolver(toy, cfg, np.random.default_rng(4)).dense()


def test_all_graph_factories_structure_and_binary():
    specs = [
        {"name": "cycle", "type": "cycle", "n": 8},
        {"name": "sink", "type": "sink", "n": 30, "sink_size": 7,
         "main_p": .1, "sink_p": .3, "bridge_p": .1},
        {"name": "blocks", "type": "communities", "n": 30, "p_in": .25, "p_out": .02},
        {"name": "random", "type": "random", "n": 30, "p": .1},
    ]
    for spec in specs:
        graph = GraphFactory(np.random.default_rng(4)).build(spec)
        assert graph.W.shape == (spec["n"], spec["n"])
        assert np.all(graph.W.data == 1)
        assert np.all(graph.W.diagonal() == 0)
        assert TransitionModel(graph.W).column_sum_error() <= 1e-14
    sink = GraphFactory(np.random.default_rng(1)).build(specs[1])
    assert sink.W[23:, :23].nnz == 0
    assert sink.W[:23, 23:].nnz >= 1
    cycle = GraphFactory(np.random.default_rng(1)).build(specs[0])
    assert cycle.W.nnz == 8 and cycle.meta["degenerate_ties"]
    with pytest.raises(ValueError):
        GraphData("invalid", sparse.csr_matrix(np.ones((3, 2))))


@pytest.mark.parametrize("compressed", [False, True])
def test_edgelist_comments_gzip_relabel_duplicates_loops(tmp_path, compressed):
    contents = "# Directed edges\n\n100 500\n500 900\n100 500\n900 900\n900 100\n"
    path = tmp_path / ("sample.txt.gz" if compressed else "sample.txt")
    if compressed:
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            handle.write(contents)
    else:
        path.write_text(contents, encoding="utf-8")
    graph = GraphFactory(np.random.default_rng(5), tmp_path).build(
        {"name": "edges", "type": "edgelist", "path": path.name})
    assert graph.W.shape == (3, 3)
    assert graph.W.nnz == 3
    assert graph.meta["removed_self_loops"] == 1
    assert graph.meta["removed_duplicates"] == 1
    assert graph.meta["original_node_ids"] == ["100", "500", "900"]
    assert graph.W[0, 1] == 1 and graph.W[2, 0] == 1


def test_edge_perturbation_reproducibility_and_distance():
    graph = GraphFactory(np.random.default_rng(2)).build({"name": "rand", "type": "random", "n": 35, "p": .3})
    a = EdgePerturber(np.random.default_rng(5)).remove_edges(graph.W, .2)
    b = EdgePerturber(np.random.default_rng(5)).remove_edges(graph.W, .2)
    assert (a != b).nnz == 0
    assert graph.W.nnz - a.nnz == round(.2 * graph.W.nnz)
    assert l1_distance([.25, .75], [.5, .5]) == pytest.approx(.5)
    with pytest.raises(ValueError):
        EdgePerturber(np.random.default_rng(5)).remove_edges(graph.W, 1.5)


def test_rank_metrics_and_observed_stability():
    a, b = [0.7, 0.2, 0.1], [0.6, 0.1, 0.3]
    assert top_k_overlap(a, b, 2) == .5
    assert kendall(a, a) == pytest.approx(1.0)
    assert np.isnan(kendall([1, 1, 1], a))
    history = pd.DataFrame({"iter": [0, 1, 2, 3], "residual_l1": [1, .1, .01, .001],
                            "topk_matches_truth": [False, True, False, True]})
    assert first_iter_below(history, .02) == 2
    assert first_iter_true(history) == 1
    assert first_iter_stably_true(history) == 3
    assert first_iter_below(history, 1e-6) is None


def test_invalid_config_and_runner_smoke_in_tmp_root(tmp_path):
    config = Config.from_yaml(ROOT / "pageRank/configs/config.yaml").to_dict()
    config["graphs"] = [{"name": "toy", "type": "toy_dangling"}]
    config["pageRank"]["alphas"] = [.85]
    config["pageRank"]["max_iter"] = 180
    config["reference"]["arnoldi"]["enabled"] = False
    config["perturbation"]["enabled"] = False
    config["plots"]["enabled"] = False
    config["scaling"]["enabled"] = False
    config["experiment"]["name"] = "test_integration"
    summary = ExperimentRunner(Config(config), tmp_path).run()
    assert len(summary) == 1
    assert bool(summary.loc[0, "certificate_sound"]) and bool(summary.loc[0, "bound_valid"])
    assert (tmp_path / "results/tables/test_integration_summary.csv").exists()
    assert (tmp_path / "results/tables/test_integration_config_resolved.yaml").exists()
    assert len(list((tmp_path / "results/tables/histories").glob("test_integration_*.csv"))) == 1
    config["pageRank"]["alphas"] = [1.01]
    with pytest.raises(ConfigError, match="alphas"):
        validate_pagerank_config(Config(config))
    config["pageRank"]["alphas"] = [.85]
    config["graphs"][0]["type"] = "unknown"
    with pytest.raises(ConfigError, match="graph type"):
        validate_pagerank_config(Config(config))


def test_gmres_and_power_share_certified_forward_error_target():
    _, op = toy_operator(.85)
    eps1 = 1e-8
    power = PowerIterationSolver(op, RankCertifier(.85, 2, "l1_pair"), 1e-12, 150, False).run(
        np.ones(4)/4)
    power_iter = first_iter_below(power.history, (1-.85)*eps1)
    assert power_iter is not None
    gmres_target = (1-.85)*eps1/np.sqrt(4)
    result = ReferenceSolver(op, small_config(), np.random.default_rng(4)).gmres(gmres_target)
    assert result.error_bound <= eps1
    assert result.matvecs > 0


def test_controlled_scaling_outputs(tmp_path):
    cfg = Config.from_yaml(ROOT / "pageRank/configs/config.yaml").to_dict()
    cfg["experiment"]["name"] = "test_scaling"
    cfg["graphs"] = [{"name": "toy", "type": "toy_dangling"}]
    cfg["pageRank"]["alphas"] = [.85]
    cfg["perturbation"]["enabled"] = False
    cfg["reference"]["arnoldi"]["enabled"] = False
    cfg["plots"]["enabled"] = False
    cfg["scaling"].update({"sizes": [20, 40], "mean_outdegree": 4, "repeats": 1})
    ExperimentRunner(Config(cfg), tmp_path).run()
    table = pd.read_csv(tmp_path / "results/tables/test_scaling_scaling.csv")
    assert table.n.tolist() == [20, 40]
    assert table.sparse_storage_bytes.iloc[1] > table.sparse_storage_bytes.iloc[0]
    assert table.residual_converged.all()


def test_runner_plots_and_perturbations(tmp_path):
    cfg = Config.from_yaml(ROOT / "pageRank/configs/config.yaml").to_dict()
    cfg["experiment"]["name"] = "test_figures"
    cfg["graphs"] = [{"name": "toy", "type": "toy_dangling"}]
    cfg["pageRank"]["alphas"] = [.85]
    cfg["scaling"]["enabled"] = False
    cfg["perturbation"].update({"enabled": True, "alpha": .85,
                                 "fractions": [.25], "repeats": 1})
    cfg["reference"]["arnoldi"]["enabled"] = False
    cfg["plots"].update({"enabled": True, "dpi": 70})
    ExperimentRunner(Config(cfg), tmp_path).run()
    figs = list((tmp_path / "results/figures").glob("test_figures_*.png"))
    assert len(figs) == 2
    pert = pd.read_csv(tmp_path / "results/tables/test_figures_perturbations.csv")
    assert pert.removed_edges.iloc[0] == 1
    assert 0 <= pert.topk_overlap.iloc[0] <= 1


def test_edgelist_department_labels_include_isolated_node(tmp_path):
    edges = tmp_path / "sample.txt.gz"
    labels = tmp_path / "labels.txt.gz"
    with gzip.open(edges, "wt", encoding="utf-8") as handle:
        handle.write("# src dst\n10 20\n10 20\n20 20\n20 30\n")
    with gzip.open(labels, "wt", encoding="utf-8") as handle:
        handle.write("# node department\n10 1\n20 1\n30 2\n99 3\n")
    graph = GraphFactory(np.random.default_rng(1), tmp_path).build({
        "name": "fixture", "type": "edgelist", "path": edges.name,
        "labels_path": labels.name, "expected_n": 4, "expected_raw_edges": 4})
    assert graph.W.shape == (4, 4) and graph.W.nnz == 2
    assert graph.meta["original_node_ids"] == ["10", "20", "30", "99"]
    assert graph.meta["department_by_index"] == [1, 1, 2, 3]
    assert graph.meta["removed_duplicates"] == 1
    assert graph.meta["removed_self_loops"] == 1
    assert len(graph.meta["dataset_sha256"]) == 64
    assert TransitionModel(graph.W).n_dangling == 2


def test_edgelist_autodownload_and_expected_data_check(tmp_path, monkeypatch):
    import io
    content = gzip.compress(b"# source target\n10 20\n20 30\n")
    requested = []

    def fake_urlopen(url, timeout):
        requested.append((url, timeout))
        return io.BytesIO(content)

    monkeypatch.setattr("prcert.graphs.urlopen", fake_urlopen)
    spec = {"name": "fixture", "type": "edgelist", "path": "data/graph.txt.gz",
            "download_if_missing": True, "download_url": "https://example.test/graph.gz",
            "download_timeout_seconds": 7, "expected_n": 3, "expected_raw_edges": 2}
    graph = GraphFactory(np.random.default_rng(1), tmp_path).build(spec)
    assert graph.W.shape == (3, 3) and graph.W.nnz == 2
    assert requested == [(spec["download_url"], 7)]
    assert (tmp_path / "data/graph.txt.gz").exists()
    spec["expected_raw_edges"] = 3
    with pytest.raises(ValueError, match="expected 3 edge records"):
        GraphFactory(np.random.default_rng(1), tmp_path).build(spec)


def test_invalid_email_download_config():
    original = Config.from_yaml(ROOT / "pageRank/configs/config.yaml").to_dict()
    spec = next(g for g in original["graphs"] if g["name"] == "email_eu_core")
    assert validate_pagerank_config(Config(original))
    spec["download_timeout_seconds"] = -1
    with pytest.raises(ConfigError, match="download_timeout_seconds"):
        validate_pagerank_config(Config(original))


def test_email_style_fixture_runner_writes_audit_and_topk(tmp_path):
    path = tmp_path / "data" / "small-email.txt.gz"
    path.parent.mkdir(parents=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write("1 2\n1 3\n2 1\n2 3\n3 1\n3 4\n4 1\n")
    labels = tmp_path / "data" / "labels.txt.gz"
    with gzip.open(labels, "wt", encoding="utf-8") as handle:
        handle.write("1 0\n2 0\n3 1\n4 1\n")
    cfg = Config.from_yaml(ROOT / "pageRank/configs/config.yaml").to_dict()
    cfg["experiment"]["name"] = "test_email_fixture"
    cfg["graphs"] = [{"name": "small_email_fixture", "type": "edgelist",
                      "path": "data/small-email.txt.gz", "labels_path": "data/labels.txt.gz"}]
    cfg["pageRank"]["alphas"] = [.85]
    cfg["reference"]["arnoldi"]["enabled"] = False
    cfg["perturbation"]["enabled"] = False
    cfg["scaling"]["enabled"] = False
    cfg["plots"]["enabled"] = False
    summary = ExperimentRunner(Config(cfg), tmp_path).run()
    assert len(summary) == 1 and summary["certificate_sound"].all()
    audit = pd.read_csv(tmp_path / "results/tables/test_email_fixture_dataset_audit.csv")
    ranking = pd.read_csv(tmp_path / "results/tables/test_email_fixture_topk_rankings.csv")
    assert audit.cleaned_directed_edges.iloc[0] == 7
    assert audit.departments.iloc[0] == 2
    assert set(ranking.original_node_id).issubset({1, 2, 3, 4})
    assert len(ranking) == 3  # top-2 plus the boundary node

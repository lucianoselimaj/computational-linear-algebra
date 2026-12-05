"""Config-driven experiments: verification, baselines, perturbations and outputs."""
import re
import tracemalloc

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common.config import ConfigError
from common.experiment import BaseExperiment
from prcert.certificate import RankCertifier
from prcert.graphs import GraphFactory
from prcert.metrics import (first_iter_below, first_iter_stably_true, first_iter_true,
                            kendall, l1_distance, top_k_overlap)
from prcert.operator import GoogleOperator, TransitionModel, build_vectors
from prcert.perturbation import EdgePerturber
from prcert.reference import ReferenceSolver
from prcert.solver import PowerIterationSolver


def _positive_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value) and value > 0


def _positive_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _probability(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value) and 0 <= value <= 1


def validate_pagerank_config(config):
    """Validate every top-level section and each graph-specific requirement."""
    config.validate({
        "experiment.name": lambda x: isinstance(x, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", x) is not None,
        "experiment.master_seed": lambda x: isinstance(x, int) and not isinstance(x, bool) and x >= 0,
        "experiment.output_dir": lambda x: isinstance(x, str) and len(x) > 0,
        "experiment.log_level": lambda x: x in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"),
        "graphs": lambda x: isinstance(x, list) and len(x) > 0,
        "model.dangling_distribution": lambda x: x in ("uniform", "personalization"),
        "model.personalization.type": lambda x: x in ("uniform", "focused"),
        "model.personalization.node": lambda x: isinstance(x, int) and not isinstance(x, bool) and x >= 0,
        "model.personalization.eta": lambda x: _probability(x) and x < 1,
        "pagerank.alphas": lambda x: isinstance(x, list) and bool(x) and all(_probability(a) and 0 < a < 1 for a in x) and len(set(x)) == len(x),
        "pagerank.tol_l1": _positive_number,
        "pagerank.max_iter": _positive_int,
        "pagerank.start_vector": lambda x: x in ("uniform", "personalization", "random"),
        "pagerank.renormalize_each_iteration": lambda x: isinstance(x, bool),
        "certification.top_k": _positive_int,
        "certification.pair_threshold": lambda x: x in ("l1_pair", "linf"),
        "certification.report_tolerances": lambda x: isinstance(x, list) and bool(x) and all(_positive_number(t) for t in x),
        "certification.validation_slack": lambda x: isinstance(x, (int, float)) and x >= 0,
        "reference.dense_max_n": _positive_int,
        "reference.gmres.atol": _positive_number,
        "reference.gmres.comparison_eps1": _positive_number,
        "reference.gmres.restart": _positive_int,
        "reference.gmres.maxiter": _positive_int,
        "reference.arnoldi.enabled": lambda x: isinstance(x, bool),
        "reference.arnoldi.tol": _positive_number,
        "reference.arnoldi.maxiter": _positive_int,
        "reference.arnoldi.max_n": _positive_int,
        "reference.arnoldi.eigenvalue_tol": _positive_number,
        "perturbation.enabled": lambda x: isinstance(x, bool),
        "perturbation.alpha": lambda x: _probability(x) and 0 < x < 1,
        "perturbation.fractions": lambda x: isinstance(x, list) and bool(x) and all(_probability(f) for f in x),
        "perturbation.repeats": _positive_int,
        "scaling.enabled": lambda x: isinstance(x, bool),
        "scaling.alpha": lambda x: _probability(x) and 0 < x < 1,
        "scaling.sizes": lambda x: isinstance(x, list) and len(x) >= 2 and all(_positive_int(n) and n >= 2 for n in x) and len(set(x)) == len(x),
        "scaling.mean_outdegree": _positive_number,
        "scaling.repeats": _positive_int,
        "plots.enabled": lambda x: isinstance(x, bool),
        "plots.dpi": _positive_int,
    })
    if config.get("perturbation.enabled") and config.get("perturbation.alpha") not in config.get("pagerank.alphas"):
        raise ConfigError("perturbation.alpha must also appear in pagerank.alphas")
    if config.get("scaling.enabled"):
        if config.get("scaling.alpha") not in config.get("pagerank.alphas"):
            raise ConfigError("scaling.alpha must also appear in pagerank.alphas")
        if config.get("scaling.mean_outdegree") >= min(config.get("scaling.sizes")):
            raise ConfigError("scaling.mean_outdegree must be smaller than the smallest n")
    used_names = set()
    valid_types = {"toy_dangling", "cycle", "sink", "communities", "random", "edgelist"}
    parameters = {"toy_dangling": (), "cycle": ("n",), "random": ("n", "p"),
                  "sink": ("n", "sink_size", "main_p", "sink_p", "bridge_p"),
                  "communities": ("n", "p_in", "p_out"), "edgelist": ("path",)}
    for spec in config.get("graphs"):
        if not isinstance(spec, dict) or not isinstance(spec.get("name"), str) or not re.fullmatch(r"[A-Za-z0-9_-]+", spec["name"]):
            raise ConfigError(f"Each graph needs a filesystem-safe name: {spec!r}")
        if spec["name"] in used_names:
            raise ConfigError(f"Duplicate graph name: {spec['name']}")
        used_names.add(spec["name"])
        kind = spec.get("type")
        if kind not in valid_types:
            raise ConfigError(f"Invalid graph type for {spec['name']}: {kind!r}")
        if not isinstance(spec.get("enabled", True), bool):
            raise ConfigError(f"Invalid enabled flag for graph {spec['name']}")
        for field in parameters[kind]:
            if field not in spec:
                raise ConfigError(f"Graph {spec['name']} requires '{field}'")
        for field in ("n", "sink_size"):
            if field in spec and not _positive_int(spec[field]):
                raise ConfigError(f"Graph {spec['name']} requires positive integer '{field}'")
        for field in ("p", "main_p", "sink_p", "bridge_p", "p_in", "p_out"):
            if field in spec and not _probability(spec[field]):
                raise ConfigError(f"Graph {spec['name']}: '{field}' must be in [0,1]")
        if kind == "edgelist":
            for field in ("path", "labels_path", "source_url", "download_url", "labels_url"):
                if field in spec and (not isinstance(spec[field], str) or not spec[field]):
                    raise ConfigError(f"Graph {spec['name']}: {field} must be a nonempty string")
            if "labels_url" in spec and "labels_path" not in spec:
                raise ConfigError(f"Graph {spec['name']}: labels_url requires labels_path")
            if "download_if_missing" in spec and not isinstance(spec["download_if_missing"], bool):
                raise ConfigError(f"Graph {spec['name']}: download_if_missing must be boolean")
            if spec.get("download_if_missing", False):
                if not str(spec.get("download_url", "")).startswith("https://"):
                    raise ConfigError(f"Graph {spec['name']}: download_url must be HTTPS")
                if "labels_path" in spec and not str(spec.get("labels_url", "")).startswith("https://"):
                    raise ConfigError(f"Graph {spec['name']}: labels_url must be HTTPS")
                if not _positive_number(spec.get("download_timeout_seconds")):
                    raise ConfigError(f"Graph {spec['name']}: download_timeout_seconds must be positive")
            for field in ("expected_n", "expected_raw_edges", "expected_labeled_nodes", "expected_departments"):
                if field in spec and not _positive_int(spec[field]):
                    raise ConfigError(f"Graph {spec['name']}: {field} must be a positive integer")
        if kind == "sink" and not (spec["n"] >= 4 and 2 <= spec["sink_size"] < spec["n"]):
            raise ConfigError(f"Graph {spec['name']}: requires n >= 4 and 2 <= sink_size < n")
        if kind == "communities" and not (spec["n"] >= 4 and spec["p_in"] >= spec["p_out"]):
            raise ConfigError(f"Graph {spec['name']}: require n>=4 and p_in>=p_out")
        if kind in ("cycle", "random") and spec["n"] < 2:
            raise ConfigError(f"Graph {spec['name']}: requires n >= 2")
    if not any(spec.get("enabled", True) for spec in config.get("graphs")):
        raise ConfigError("Enable at least one graph")
    return config


def _sparse_bytes(matrix):
    return matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes


def _peak_bytes(callback):
    """Python-tracked peak allocations; not a full native-process RSS measurement."""
    tracemalloc.start()
    try:
        result = callback()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return result, peak


class ExperimentRunner(BaseExperiment):
    def __init__(self, config, root):
        validate_pagerank_config(config)
        super().__init__(config, root)

    def _initial(self, n, v, graph_name, alpha):
        method = self.config.get("pagerank.start_vector")
        if method == "uniform":
            return np.full(n, 1.0 / n)
        if method == "personalization":
            return v.copy()
        rng = self.seeds.rng(f"initial:{graph_name}:{alpha}")
        x = rng.random(n)
        return x / x.sum()

    def _plot_history(self, graph_name, alpha, history, certified, stable):
        fig, ax = plt.subplots(figsize=(7, 4))
        for column, label in (("residual_l1", "residual 1-norm"),
                              ("err_bound", "certified error bound"),
                              ("true_l1_error", "reference difference 1-norm")):
            if column in history:
                ax.semilogy(history["iter"], np.maximum(history[column], np.finfo(float).tiny),
                            label=label)
        if certified is not None:
            ax.axvline(certified, linestyle="--", label="certified ordered top-k")
        if stable is not None:
            ax.axvline(stable, linestyle=":", label="observed stable top-k")
        ax.set(xlabel="power updates", ylabel="1-norm", title=f"{graph_name}, alpha={alpha:g}")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
        self.writer.save_figure(f"history_{graph_name}_a{str(alpha).replace('.', 'p')}", fig,
                                self.config.get("plots.dpi"))
        plt.close(fig)

    def _plot_summary(self, graph_name, rows):
        fig, ax = plt.subplots(figsize=(7, 4))
        alphas = [row["alpha"] for row in rows]
        for field, label in (("iter_residual_goal", "residual goal"),
                             ("certified_iteration", "certified top-k"),
                             ("stably_correct_iteration", "observed stable top-k")):
            ax.plot(alphas, [row[field] if row[field] is not None else np.nan for row in rows],
                    marker="o", label=label)
        ax.set(xlabel="damping alpha", ylabel="power updates", title=f"{graph_name}: accuracy vs certification")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
        self.writer.save_figure(f"summary_{graph_name}", fig, self.config.get("plots.dpi"))
        plt.close(fig)

    def _perturb(self, graph, alpha, original, v, u):
        if graph.meta.get("degenerate_ties"):
            return [], float("nan"), float("nan")
        records = []
        k = self.config.get("certification.top_k")
        ref_cfg = self.config.get("reference")
        for fraction in self.config.get("perturbation.fractions"):
            for repeat in range(self.config.get("perturbation.repeats")):
                key = f"perturb:{graph.name}:{alpha}:{fraction}:{repeat}"
                W = EdgePerturber(self.seeds.rng(key)).remove_edges(graph.W, fraction)
                removed = graph.W.nnz - W.nnz
                p_op = GoogleOperator(TransitionModel(W), alpha, v, u)
                ref = ReferenceSolver(p_op, ref_cfg, self.seeds.rng(key + ":reference")).ground_truth()
                records.append({"graph": graph.name, "alpha": alpha, "fraction": fraction,
                                "repeat": repeat, "removed_edges": removed,
                                "l1_change": l1_distance(original, ref.x) if removed else np.nan,
                                "kendall": kendall(original, ref.x) if removed else np.nan,
                                "topk_overlap": top_k_overlap(original, ref.x, k) if removed else np.nan})
        table = pd.DataFrame(records)
        return records, float(table.kendall.mean()), float(table.topk_overlap.mean())

    def _run_scaling(self):
        """Fixed expected out-degree makes CSR storage scale linearly with n."""
        cfg = self.config.get("scaling")
        if not cfg["enabled"]:
            return
        records = []
        for n in cfg["sizes"]:
            for repeat in range(cfg["repeats"]):
                spec = {"name": f"scaling_n{n}", "type": "random", "n": n,
                        "p": cfg["mean_outdegree"] / (n - 1)}
                graph = GraphFactory(self.seeds.rng(f"scaling:{n}:{repeat}"), self.root).build(spec)
                model = TransitionModel(graph.W)
                if model.column_sum_error() > self.config.get("certification.validation_slack"):
                    raise AssertionError(f"Invalid scaling graph columns at n={n}")
                v, u = build_vectors(n, self.config.get("model"))
                op = GoogleOperator(model, cfg["alpha"], v, u)
                cert = RankCertifier(cfg["alpha"], self.config.get("certification.top_k"),
                                     self.config.get("certification.pair_threshold"))
                solver = PowerIterationSolver(op, cert, self.config.get("pagerank.tol_l1"),
                                              self.config.get("pagerank.max_iter"),
                                              self.config.get("pagerank.renormalize_each_iteration"))
                x0 = self._initial(n, v, f"scaling_n{n}_repeat{repeat}", cfg["alpha"])
                result, peak = _peak_bytes(lambda: solver.run(x0))
                records.append({"n": n, "repeat": repeat, "mean_outdegree_target": cfg["mean_outdegree"],
                                "alpha": cfg["alpha"], "nnz": graph.W.nnz,
                                "sparse_storage_bytes": _sparse_bytes(graph.W) + _sparse_bytes(model.S) + model.d.nbytes,
                                "peak_python_bytes": peak, "seconds": result.seconds,
                                "iterations": result.iterations, "matvecs": result.matvecs,
                                "certified_iteration": first_iter_true(result.history, "topk_certified"),
                                "bound_final": float(result.history.iloc[-1].err_bound),
                                "residual_converged": result.converged})
        table = pd.DataFrame(records)
        self.writer.save_table("scaling", table)
        if self.config.get("plots.enabled"):
            aggregate = table.groupby("n", as_index=False)["seconds"].median()
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.plot(aggregate.n, aggregate.seconds, marker="o", label="median power-solver wall time")
            ax.set(xlabel="nodes n (fixed expected out-degree)", ylabel="seconds",
                   title=f"Sparse PageRank scaling, alpha={cfg['alpha']}")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)
            self.writer.save_figure("scaling_random", fig, self.config.get("plots.dpi"))
            plt.close(fig)
        self.logger.info("Scaling runs: %d sizes, %d repetitions", len(cfg["sizes"]), cfg["repeats"])

    def run(self):
        self.writer.write_metadata(self.config)
        rows = []
        perturb_rows = []
        audit_rows = []
        ranking_rows = []
        alphas = self.config.get("pagerank.alphas")
        ref_cfg = self.config.get("reference")
        k = self.config.get("certification.top_k")
        tolerance = self.config.get("pagerank.tol_l1")
        for spec in self.config.get("graphs"):
            if not spec.get("enabled", True):
                self.logger.info("Disabled graph: %s", spec["name"])
                continue
            graph = GraphFactory(self.seeds.rng(f"graph:{spec['name']}"), self.root).build(spec)
            n = graph.W.shape[0]
            if k > n:
                raise ConfigError(f"certification.top_k={k} exceeds n={n} for {graph.name}")
            model = TransitionModel(graph.W)
            if model.column_sum_error() > self.config.get("certification.validation_slack"):
                raise AssertionError(f"Invalid transition columns for {graph.name}")
            v, u = build_vectors(n, self.config.get("model"))
            if graph.meta.get("type") == "edgelist":
                outdegree = np.asarray(graph.W.sum(axis=1)).ravel()
                indegree = np.asarray(graph.W.sum(axis=0)).ravel()
                audit_rows.append({"graph": graph.name, "n": n, "cleaned_directed_edges": graph.W.nnz,
                                   "raw_edge_records": graph.meta["raw_edges"],
                                   "dropped_self_loops": graph.meta["removed_self_loops"],
                                   "dropped_duplicates": graph.meta["removed_duplicates"],
                                   "dangling_nodes": model.n_dangling,
                                   "zero_indegree_nodes": int(np.count_nonzero(indegree == 0)),
                                   "max_outdegree": int(outdegree.max()),
                                   "max_indegree": int(indegree.max()),
                                   "labeled_nodes": graph.meta["labeled_nodes"],
                                   "departments": graph.meta["department_count"],
                                   "source_url": graph.meta["source_url"],
                                   "edge_file_sha256": graph.meta["dataset_sha256"],
                                   "labels_file_sha256": graph.meta["labels_sha256"]})
            graph_rows = []
            for alpha in alphas:
                op = GoogleOperator(model, alpha, v, u)
                cert = RankCertifier(alpha, k, self.config.get("certification.pair_threshold"))
                reference, reference_peak = _peak_bytes(lambda: ReferenceSolver(
                    op, ref_cfg, self.seeds.rng(f"reference:{graph.name}:{alpha}")).ground_truth())
                solver = PowerIterationSolver(op, cert, tolerance,
                                              self.config.get("pagerank.max_iter"),
                                              self.config.get("pagerank.renormalize_each_iteration"))
                x0 = self._initial(n, v, graph.name, alpha)
                result, solver_peak = _peak_bytes(lambda: solver.run(x0, reference.x))
                history = result.history
                if graph.meta.get("type") == "edgelist":
                    outdegree = np.asarray(graph.W.sum(axis=1)).ravel()
                    indegree = np.asarray(graph.W.sum(axis=0)).ravel()
                    all_order = np.lexsort((np.arange(n), -reference.x))
                    # Include rank k+1: it determines membership at the top-k boundary.
                    for position, node in enumerate(all_order[:min(n, k + 1)]):
                        node = int(node)
                        ranking_rows.append({"graph": graph.name, "alpha": alpha,
                                             "rank": position + 1, "index": node,
                                             "original_node_id": graph.meta["original_node_ids"][node],
                                             "department": graph.meta["department_by_index"][node],
                                             "score_reference": float(reference.x[node]),
                                             "reference_error_bound_l1": reference.error_bound,
                                             "gap_to_next": (float(reference.x[node] - reference.x[all_order[position+1]])
                                                             if position + 1 < n else np.nan),
                                             "indegree": int(indegree[node]),
                                             "outdegree": int(outdegree[node])})
                # Both methods are checked for the SAME certified 1-norm forward-error target.
                eps1 = ref_cfg["gmres"]["comparison_eps1"]
                tau2 = (1 - alpha) * eps1 / np.sqrt(n)
                gmres_matched, gmres_matched_peak = _peak_bytes(lambda: ReferenceSolver(
                    op, ref_cfg, self.seeds.rng(f"gmres_matched:{graph.name}:{alpha}")).gmres(tau2))
                if gmres_matched.error_bound > eps1 + self.config.get("certification.validation_slack"):
                    raise AssertionError(f"Matched GMRES missed certified target: {graph.name}, alpha={alpha}")
                power_eps_iter = first_iter_below(history, (1 - alpha) * eps1)
                if graph.meta.get("degenerate_ties"):
                    history["topk_matches_truth"] = np.nan
                truth_bound = reference.error_bound
                reference_topk_certified = cert.assess(reference.x, reference.residual_l1).topk_certified
                # The reference solution itself has a certified, nonzero error bound.
                slack = self.config.get("certification.validation_slack")
                bound_valid = bool(np.all(history.true_l1_error <= history.err_bound + truth_bound + slack))
                certified_sound = bool((~history.loc[history.topk_certified, "topk_matches_truth"].eq(False)).all())
                if not bound_valid or not certified_sound:
                    raise AssertionError(f"Certificate validation failed: {graph.name}, alpha={alpha}")
                certified_iter = first_iter_true(history, "topk_certified")
                stable_iter = first_iter_stably_true(history)
                correct_iter = first_iter_true(history)
                residual_iter = first_iter_below(history, tolerance)
                arnoldi = None
                arnoldi_peak = np.nan
                if (ref_cfg["arnoldi"]["enabled"] and 2 < n <= ref_cfg["arnoldi"]["max_n"]):
                    arnoldi, arnoldi_peak = _peak_bytes(lambda: ReferenceSolver(
                        op, ref_cfg, self.seeds.rng(f"arnoldi:{graph.name}:{alpha}")).arnoldi())
                corr, overlap = np.nan, np.nan
                if self.config.get("perturbation.enabled") and alpha == self.config.get("perturbation.alpha"):
                    subrows, corr, overlap = self._perturb(graph, alpha, reference.x, v, u)
                    perturb_rows += subrows
                row = {"graph": graph.name, "n": n, "nnz": graph.W.nnz,
                       "dangling": model.n_dangling, "alpha": alpha,
                       "iterations": result.iterations, "matvecs": result.matvecs,
                       "seconds": result.seconds, "converged": result.converged,
                       "peak_python_bytes": solver_peak,
                       "sparse_storage_bytes": _sparse_bytes(graph.W) + _sparse_bytes(model.S) + model.d.nbytes,
                       "gmres_matched_eps1": eps1, "gmres_matched_tau2": tau2,
                       "gmres_matched_matvecs": gmres_matched.matvecs,
                       "gmres_matched_seconds": gmres_matched.seconds,
                       "gmres_matched_peak_python_bytes": gmres_matched_peak,
                       "gmres_matched_error_bound": gmres_matched.error_bound,
                       "power_iter_eps1": power_eps_iter,
                       "power_matvecs_eps1": power_eps_iter + 1 if power_eps_iter is not None else np.nan,
                       "truth_type": reference.method, "truth_error_bound": truth_bound,
                       "reference_topk_certified": reference_topk_certified,
                       "truth_matvecs": reference.matvecs, "truth_seconds": reference.seconds,
                       "truth_peak_python_bytes": reference_peak,
                       "certified_iteration": certified_iter, "correct_iteration": correct_iter,
                       "stably_correct_iteration": stable_iter, "iter_residual_goal": residual_iter,
                       "final_residual_l1": float(history.iloc[-1].residual_l1),
                       "final_error_bound": float(history.iloc[-1].err_bound),
                       "kendall_mean": corr, "topk_overlap_mean": overlap,
                       "certificate_sound": certified_sound, "bound_valid": bound_valid,
                       "arnoldi_matvecs": arnoldi.matvecs if arnoldi else np.nan,
                       "arnoldi_seconds": arnoldi.seconds if arnoldi else np.nan,
                       "arnoldi_peak_python_bytes": arnoldi_peak,
                       "arnoldi_eigenvalue": arnoldi.eigenvalue if arnoldi else np.nan,
                       "arnoldi_residual_l1": arnoldi.residual_l1 if arnoldi else np.nan,
                       "arnoldi_l1_difference": l1_distance(reference.x, arnoldi.x) if arnoldi else np.nan}
                for reported in self.config.get("certification.report_tolerances"):
                    row[f"resid_iter_{reported:.0e}"] = first_iter_below(history, reported)
                rows.append(row)
                graph_rows.append(row)
                self.writer.save_history(f"{graph.name}_a{str(alpha).replace('.', 'p')}", history)
                if self.config.get("plots.enabled"):
                    self._plot_history(graph.name, alpha, history, certified_iter, stable_iter)
                self.logger.info("%s alpha=%.2f: updates=%s, cert=%s, stable=%s, reference=%s",
                                 graph.name, alpha, result.iterations, certified_iter, stable_iter,
                                 reference.method)
            if self.config.get("plots.enabled"):
                self._plot_summary(graph.name, graph_rows)
        summary = pd.DataFrame(rows)
        self.writer.save_table("summary", summary)
        if audit_rows:
            self.writer.save_table("dataset_audit", pd.DataFrame(audit_rows))
        if ranking_rows:
            self.writer.save_table("topk_rankings", pd.DataFrame(ranking_rows))
        if perturb_rows:
            self.writer.save_table("perturbations", pd.DataFrame(perturb_rows))
        self._run_scaling()
        return summary

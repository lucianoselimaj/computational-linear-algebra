"""Binary directed graphs with source rows: W[i, j] means i -> j."""
from dataclasses import dataclass, field
import gzip
import hashlib
import shutil
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy import sparse


@dataclass
class GraphData:
    name: str
    W: sparse.csr_matrix
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        W = sparse.csr_matrix(self.W, dtype=np.float64)
        if W.shape[0] != W.shape[1] or W.shape[0] == 0:
            raise ValueError("Adjacency must be a nonempty square matrix")
        W.sum_duplicates()
        W.eliminate_zeros()
        if np.any(W.data < 0):
            raise ValueError("Adjacency cannot have negative entries")
        W.data[:] = 1.0
        W.sort_indices()
        self.W = W


class GraphFactory:
    def __init__(self, rng, root="."):
        self.rng = rng
        self.root = Path(root)

    @staticmethod
    def _from_edges(name, n, edges, meta=None):
        if n < 1:
            raise ValueError("Graph must have at least one node")
        edges = list(edges)
        if edges:
            source, target = np.asarray(edges, dtype=np.int64).T
            if np.any(source < 0) or np.any(target < 0) or np.any(source >= n) or np.any(target >= n):
                raise ValueError("Edge index outside graph")
            W = sparse.csr_matrix((np.ones(len(edges)), (source, target)), shape=(n, n))
        else:
            W = sparse.csr_matrix((n, n), dtype=np.float64)
        return GraphData(name, W, meta or {})

    def _random_edges(self, nodes, probability):
        """Independent directed Bernoulli edges, without self-links or dense n-by-n storage."""
        nodes = np.asarray(list(nodes), dtype=int)
        if not 0 <= probability <= 1:
            raise ValueError("Edge probability must lie in [0, 1]")
        result = []
        for index, source in enumerate(nodes):
            count = self.rng.binomial(len(nodes) - 1, probability)
            if count:
                positions = self.rng.choice(len(nodes) - 1, size=count, replace=False)
                positions += positions >= index
                result.extend((int(source), int(target)) for target in nodes[positions])
        return result

    def _input_file(self, relative_path, spec, url_key):
        """Use a local dataset or download its original archive if configured."""
        path = self.root / relative_path
        if path.is_file():
            return path
        url = spec.get(url_key)
        if not spec.get("download_if_missing", False) or not url:
            raise FileNotFoundError(f"Missing dataset file {path}; download it from {url or 'its source'}")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".partial")
        try:
            with urlopen(url, timeout=spec["download_timeout_seconds"]) as response:
                with temporary.open("wb") as handle:
                    shutil.copyfileobj(response, handle)
            if temporary.stat().st_size == 0:
                raise ValueError(f"Empty dataset download: {url}")
            temporary.replace(path)
        except Exception as exc:
            temporary.unlink(missing_ok=True)
            raise RuntimeError(f"Cannot fetch {url}: {exc}. Download manually to {path}") from exc
        return path

    @staticmethod
    def _sha256(path):
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    @staticmethod
    def _text_lines(path):
        opening = gzip.open if path.suffix == ".gz" else open
        return opening(path, "rt", encoding="utf-8")

    def _edgelist(self, name, spec):
        path = self._input_file(spec["path"], spec, "download_url")
        node_to_index = {}
        edges = set()
        raw_edges = loops = 0
        with self._text_lines(path) as handle:
            for number, line in enumerate(handle, 1):
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                tokens = stripped.split()
                if len(tokens) != 2:
                    raise ValueError(f"{path}:{number}: expected source and destination IDs")
                raw_edges += 1
                src, dst = tokens
                for node in (src, dst):
                    if node not in node_to_index:
                        node_to_index[node] = len(node_to_index)
                a, b = node_to_index[src], node_to_index[dst]
                if a == b:
                    loops += 1
                else:
                    edges.add((a, b))

        labels = {}
        label_path = None
        if "labels_path" in spec:
            label_path = self._input_file(spec["labels_path"], spec, "labels_url")
            with self._text_lines(label_path) as handle:
                for number, line in enumerate(handle, 1):
                    stripped = line.strip()
                    if not stripped or stripped.startswith("#"):
                        continue
                    fields = stripped.split()
                    if len(fields) != 2:
                        raise ValueError(f"{label_path}:{number}: expected NODEID DEPARTMENT")
                    node, department = fields
                    if node in labels:
                        raise ValueError(f"{label_path}:{number}: duplicate node {node}")
                    labels[node] = int(department)
                    if labels[node] < 0:
                        raise ValueError(f"{label_path}:{number}: negative department ID")
            # Include label-only nodes as isolated nodes, not just edge endpoints.
            for node in labels:
                if node not in node_to_index:
                    node_to_index[node] = len(node_to_index)

        if not node_to_index:
            raise ValueError(f"Edge list has no nodes: {path}")
        if "expected_n" in spec and len(node_to_index) != spec["expected_n"]:
            raise ValueError(f"{name}: expected {spec['expected_n']} nodes; read {len(node_to_index)}")
        if "expected_raw_edges" in spec and raw_edges != spec["expected_raw_edges"]:
            raise ValueError(f"{name}: expected {spec['expected_raw_edges']} edge records; read {raw_edges}")
        if "expected_labeled_nodes" in spec and len(labels) != spec["expected_labeled_nodes"]:
            raise ValueError(f"{name}: expected {spec['expected_labeled_nodes']} labeled nodes; read {len(labels)}")
        if "expected_departments" in spec and len(set(labels.values())) != spec["expected_departments"]:
            raise ValueError(f"{name}: expected {spec['expected_departments']} departments; read {len(set(labels.values()))}")
        original_ids = list(node_to_index)
        meta = {"type": "edgelist", "path": str(spec["path"]),
                "raw_edges": raw_edges, "removed_self_loops": loops,
                "removed_duplicates": raw_edges - loops - len(edges),
                "original_node_ids": original_ids,
                "dataset_sha256": self._sha256(path),
                "source_url": spec.get("source_url", spec.get("download_url", "")),
                "department_by_index": [labels.get(node) for node in original_ids],
                "labeled_nodes": len(labels),
                "department_count": len(set(labels.values())) if labels else 0,
                "labels_sha256": self._sha256(label_path) if label_path else None}
        return self._from_edges(name, len(node_to_index), sorted(edges), meta)

    def build(self, spec):
        name, kind = spec["name"], spec["type"]
        if kind == "edgelist":
            return self._edgelist(name, spec)
        if kind == "toy_dangling":
            return self._from_edges(name, 4, [(0, 1), (0, 2), (1, 2), (2, 0)],
                                    {"type": kind})
        n = int(spec["n"])
        if kind == "cycle":
            if n < 2:
                raise ValueError("Cycle requires at least two nodes")
            return self._from_edges(name, n, [(i, (i + 1) % n) for i in range(n)],
                                    {"type": kind, "degenerate_ties": True})
        if kind == "random":
            if n < 2:
                raise ValueError("Random graph requires at least two nodes")
            edges = self._random_edges(range(n), float(spec["p"]))
        elif kind == "sink":
            sink_size = int(spec["sink_size"])
            if n < 4 or not 2 <= sink_size < n:
                raise ValueError("Sink graph requires n >= 4 and 2 <= sink_size < n")
            main_size = n - sink_size
            edges = self._random_edges(range(main_size), float(spec["main_p"]))
            sink_nodes = range(main_size, n)
            edges += [(i, main_size + (i - main_size + 1) % sink_size) for i in sink_nodes]
            edges += self._random_edges(sink_nodes, float(spec["sink_p"]))
            edges += [(0, main_size)]  # Ensure at least one incoming edge to the closed sink.
            for i in range(1, main_size):
                if self.rng.random() < float(spec["bridge_p"]):
                    edges.append((i, int(self.rng.choice(list(sink_nodes)))))
        elif kind == "communities":
            if n < 4:
                raise ValueError("Community graph requires at least four nodes")
            p_in, p_out = float(spec["p_in"]), float(spec["p_out"])
            if not (0 <= p_out <= p_in <= 1):
                raise ValueError("Require 0 <= p_out <= p_in <= 1")
            edges = []
            midpoint = n // 2
            for i in range(n):
                probabilities = np.where((np.arange(n) < midpoint) == (i < midpoint), p_in, p_out)
                targets = np.flatnonzero(self.rng.random(n) < probabilities)
                edges += [(i, int(j)) for j in targets if j != i]
        else:
            raise ValueError(f"Unknown graph type: {kind}")
        return self._from_edges(name, n, edges, {"type": kind})

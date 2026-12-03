"""Two-dimensional structural entropy of a weighted undirected graph."""
from __future__ import annotations

import heapq

import numpy as np


class _PartitionTreeNode:
    __slots__ = ("ID", "partition", "parent", "children", "vol", "g",
                 "child_h", "child_cut", "merged")

    def __init__(self, ID, partition, vol, g, children=None, parent=None,
                 child_h=0, child_cut=0):
        self.ID = ID
        self.partition = partition
        self.parent = parent
        self.children = children
        self.vol = vol
        self.g = g
        self.child_h = child_h
        self.child_cut = child_cut
        self.merged = False


def _graph_parse(adj: np.ndarray):
    n = adj.shape[0]
    adj_table = {i: set() for i in range(n)}
    vol = np.zeros(n)
    for i in range(n):
        for j in range(n):
            if adj[i, j] != 0:
                vol[i] += adj[i, j]
                adj_table[i].add(j)
    return n, float(vol.sum()), vol, adj_table


def _cut_volume(adj: np.ndarray, p1, p2) -> float:
    return float(adj[np.ix_(p1, p2)].sum())


class PartitionTree:
    def __init__(self, adj_matrix: np.ndarray):
        adj = np.asarray(adj_matrix, dtype=np.float64)
        assert adj.ndim == 2 and adj.shape[0] == adj.shape[1]
        self.adj_matrix = adj
        self.tree_node: dict[int, _PartitionTreeNode] = {}
        self.g_num_nodes, self.VOL, self.node_vol, self.adj_table = \
            _graph_parse(adj)
        self._next_id = 0
        self._build_leaves()

    def _build_leaves(self):
        for v in range(self.g_num_nodes):
            node = _PartitionTreeNode(
                ID=self._next_id, partition=[v], vol=self.node_vol[v],
                g=self.node_vol[v])
            self.tree_node[node.ID] = node
            self._next_id += 1

    def _combine_delta(self, node1, node2, cut_v, g_vol) -> float:
        v12 = node1.vol + node2.vol
        return -(2.0 * cut_v / g_vol) * np.log2(g_vol / v12)

    def _compress_delta(self, node1, p_node, g_vol) -> float:
        children = node1.children
        cut_sum = 0.0
        for child in children:
            cut_sum += self.tree_node[child].g
        return -((cut_sum - node1.g) / g_vol) * np.log2(
            node1.vol / p_node.vol)

    def _merge(self, new_id, id1, id2, cut_v):
        n1, n2 = self.tree_node[id1], self.tree_node[id2]
        node = _PartitionTreeNode(
            ID=new_id, partition=n1.partition + n2.partition,
            children={id1, id2},
            vol=n1.vol + n2.vol, g=n1.g + n2.g - 2 * cut_v,
            child_h=max(n1.child_h, n2.child_h) + 1)
        n1.parent = new_id
        n2.parent = new_id
        self.tree_node[new_id] = node

    def _compress_node(self, node_id, parent_id):
        parent = self.tree_node[parent_id]
        node = self.tree_node[node_id]
        p_child_h = parent.child_h
        node_children = node.children
        parent.child_cut += node.child_cut
        parent.children.remove(node_id)
        parent.children = parent.children.union(node_children)
        for c in node_children:
            self.tree_node[c].parent = parent_id
        com_node_child_h = node.child_h
        self.tree_node.pop(node_id)

        if (p_child_h - com_node_child_h) == 1:
            while True:
                max_child_h = max(
                    self.tree_node[f_c].child_h
                    for f_c in self.tree_node[parent_id].children)
                if self.tree_node[parent_id].child_h == (max_child_h + 1):
                    break
                self.tree_node[parent_id].child_h = max_child_h + 1
                parent_id = self.tree_node[parent_id].parent
                if parent_id is None:
                    break

    @staticmethod
    def _child_tree_depth(node_dict, nid) -> int:
        node = node_dict[nid]
        depth = 0
        while node.parent is not None:
            node = node_dict[node.parent]
            depth += 1
        return depth + node_dict[nid].child_h

    def build_coding_tree(self, k: int = 2):
        if k == 1 or self.g_num_nodes <= 1:
            return 0

        g_vol = self.VOL
        nodes = self.tree_node
        min_heap: list = []
        cmp_heap: list = []
        for i in nodes:
            for j in self.adj_table[i]:
                if j > i:
                    n1, n2 = nodes[i], nodes[j]
                    if len(n1.partition) == 1 and len(n2.partition) == 1:
                        cut_v = float(self.adj_matrix[n1.partition[0],
                                                      n2.partition[0]])
                    else:
                        cut_v = _cut_volume(
                            self.adj_matrix, n1.partition, n2.partition)
                    heapq.heappush(
                        min_heap,
                        (self._combine_delta(n1, n2, cut_v, g_vol), i, j,
                         cut_v))

        unmerged = len(nodes)
        root_id = None
        while unmerged > 1:
            if not min_heap:
                break
            diff, id1, id2, cut_v = heapq.heappop(min_heap)
            if nodes[id1].merged or nodes[id2].merged:
                continue
            nodes[id1].merged = True
            nodes[id2].merged = True
            new_id = self._next_id
            self._next_id += 1
            self._merge(new_id, id1, id2, cut_v)
            self.adj_table[new_id] = self.adj_table[id1].union(
                self.adj_table[id2])
            for i in self.adj_table[new_id]:
                self.adj_table[i].add(new_id)
            if nodes[id1].child_h > 0:
                heapq.heappush(cmp_heap, [
                    self._compress_delta(nodes[id1], nodes[new_id], g_vol),
                    id1, new_id])
            if nodes[id2].child_h > 0:
                heapq.heappush(cmp_heap, [
                    self._compress_delta(nodes[id2], nodes[new_id], g_vol),
                    id2, new_id])
            unmerged -= 1
            for ID in self.adj_table[new_id]:
                if not nodes[ID].merged:
                    n1, n2 = nodes[ID], nodes[new_id]
                    cut_v = _cut_volume(self.adj_matrix, n1.partition,
                                        n2.partition)
                    heapq.heappush(
                        min_heap,
                        (self._combine_delta(n1, n2, cut_v, g_vol), ID,
                         new_id, cut_v))
            root_id = new_id

        if unmerged > 1:
            unmerged_ids = {i for i, nd in nodes.items() if not nd.merged}
            new_child_h = max(nodes[i].child_h for i in unmerged_ids) + 1
            new_id = self._next_id
            self._next_id += 1
            node = _PartitionTreeNode(
                ID=new_id, partition=list(range(self.g_num_nodes)),
                children=unmerged_ids, vol=g_vol, g=0.0,
                child_h=new_child_h)
            nodes[new_id] = node
            for i in unmerged_ids:
                nodes[i].merged = True
                nodes[i].parent = new_id
                if nodes[i].child_h > 0:
                    heapq.heappush(cmp_heap, [
                        self._compress_delta(nodes[i], nodes[new_id], g_vol),
                        i, new_id])
            root_id = new_id

        if root_id is None:
            return 0

        while nodes[root_id].child_h > k and cmp_heap:
            diff, node_id, p_id = heapq.heappop(cmp_heap)
            if self._child_tree_depth(nodes, node_id) <= k:
                continue
            children = nodes[node_id].children
            self._compress_node(node_id, p_id)
            if nodes[root_id].child_h == k:
                break
            for e in cmp_heap:
                if e[1] == p_id:
                    if self._child_tree_depth(nodes, p_id) > k:
                        e[0] = self._compress_delta(
                            nodes[e[1]], nodes[e[2]], g_vol)
                if e[1] in children:
                    if nodes[e[1]].child_h == 0:
                        continue
                    if self._child_tree_depth(nodes, e[1]) > k:
                        e[2] = p_id
                        e[0] = self._compress_delta(
                            nodes[e[1]], nodes[p_id], g_vol)
            heapq.heapify(cmp_heap)
        return root_id

    def entropy(self) -> float:
        ent = 0.0
        for node in self.tree_node.values():
            if node.parent is not None and node.g > 0:
                parent = self.tree_node[node.parent]
                ent += -(node.g / self.VOL) * np.log2(node.vol / parent.vol)
        return float(ent)


def structural_entropy_2d(adj: np.ndarray) -> float:
    adj = np.asarray(adj, dtype=np.float64)
    n = adj.shape[0]
    if n < 2 or not np.any(adj > 0):
        return 0.0
    tree = PartitionTree(adj)
    tree.build_coding_tree(k=2)
    return tree.entropy()

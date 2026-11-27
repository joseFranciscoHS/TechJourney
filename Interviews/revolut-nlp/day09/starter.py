"""Day 09 — easy algo buffer (tree DFS / linked list)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class TreeNode:
    val: int
    left: Optional["TreeNode"] = None
    right: Optional["TreeNode"] = None


@dataclass
class ListNode:
    val: int
    next: Optional["ListNode"] = None


def longest_root_to_leaf_edges(root: Optional[TreeNode]) -> int:
    """Return number of edges on the longest root-to-leaf path. Empty tree -> 0."""
    raise NotImplementedError


def reverse_list(head: Optional[ListNode]) -> Optional[ListNode]:
    """Reverse a singly linked list. Handle empty and single-node lists."""
    raise NotImplementedError


def _demo_tree() -> TreeNode:
    #      1
    #     / \
    #    2   3
    #   /
    #  4
    return TreeNode(1, TreeNode(2, TreeNode(4)), TreeNode(3))


def _demo_list() -> ListNode:
    return ListNode(1, ListNode(2, ListNode(3)))


if __name__ == "__main__":
    print("tree demo built", _demo_tree().val)
    print("list demo built", _demo_list().val)

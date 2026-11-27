# Lesson: trees and linked lists - recursion, depth, DFS/BFS and reversal

This lesson is self-contained. You do not need any other file to follow it. Every output shown was produced by running the code in this lesson with Python 3 (standard library only; no NumPy or pandas is needed here).

**Who it is for:** you, preparing for a data-science live-coding round that includes one classic algorithm question: "find the maximum depth of a binary tree" or "reverse a linked list". These are not trick questions. They test whether you can reason about pointers, state the edge cases before coding, and explain your code while writing it. The lesson starts with what a tree and a linked list are and ends with the variants an interviewer might ask next, and with how to narrate your solution.

**Example world:** there is no business story here. We define two small classes ourselves, `TreeNode` and `ListNode`, and build every example from them.

## Why this gets asked

Data-science loops often include a short algorithm exercise to see how you think when the library cannot do the work for you. Interviewers check:

1. You ask about edge cases first (empty input, one node, a very long chain).
2. You can define the problem precisely. "Depth" in nodes or in edges? That one question prevents the most common off-by-one.
3. You write a small, correct solution and **dry-run** it on an example out loud.
4. You can say the time and space complexity, and you know where Python's recursion limit bites.
5. When you finish, you can handle a follow-up variant without starting over.

A strong answer sounds like: "Before I code: can the tree be empty? I will define depth as the number of nodes on the longest root-to-leaf path, so an empty tree is 0 and a single node is 1. Recursively, the depth of a node is 1 plus the larger depth of its two children. That is O(n) time and O(h) stack space where h is the height; for a very skewed tree with thousands of nodes Python would hit its recursion limit, so I would offer an iterative version with a stack. Let me trace it on a three-node tree."

## Glossary (read once, refer back)

- **Node:** a small object that stores a value and references to other nodes.
- **Reference / pointer:** a variable that refers to another object. In Python, `a.next = b` makes `a.next` refer to the same object as `b`; nothing is copied.
- **Linked list:** a chain of nodes where each node refers to the next. The **head** is the first node. The last node's `next` is `None`.
- **Singly linked list:** each node knows only its next node (not the previous one).
- **Tree:** nodes connected as parent and children, with no cycles. The top node is the **root**. A node with no children is a **leaf**.
- **Binary tree:** every node has at most two children, named `left` and `right`.
- **Edge:** a connection between a parent and a child. A tree with \(n\) nodes has \(n-1\) edges.
- **Depth of a node:** how far it is from the root. **Height / maximum depth of a tree:** how far the deepest leaf is from the root. It can be counted in **nodes** (the longest path has this many nodes) or in **edges** (the longest path has this many connections). Nodes = edges + 1.
- **Recursion:** a function that calls itself on a smaller version of the problem. It needs a **base case** that stops.
- **Call stack:** where Python remembers the pending function calls. Each recursive call uses one frame.
- **DFS (depth-first search):** go as deep as possible along one branch before backtracking. Implemented with recursion or an explicit **stack**.
- **BFS (breadth-first search):** visit nodes level by level. Implemented with a **queue**.
- **Stack / queue:** a stack gives back the last item you put in (LIFO); a queue gives back the first (FIFO). In Python: a `list` with `append`/`pop` is a stack; `collections.deque` with `append`/`popleft` is a queue.
- **Skewed tree:** a tree where every node has only one child, so it is really a linked list. Height equals the number of nodes.
- **Invariant:** a statement that is true before and after every loop iteration. It is how you prove a loop is correct.
- **Cycle:** a linked list whose `next` pointers eventually lead back to an earlier node, so traversal never ends.
- **Big-O:** how time or memory grows with input size \(n\). \(h\) is the tree height, \(w\) the widest level.

## Data used

We define the two node classes and a few helper functions that build and print structures. Everything else in the lesson uses these definitions.

```python
from dataclasses import dataclass
from collections import deque
import sys

@dataclass(eq=False, repr=False)
class TreeNode:
    val: int
    left: object = None     # a TreeNode, or None when there is no left child
    right: object = None    # a TreeNode, or None

    def __repr__(self):
        return f"TreeNode({self.val})"

@dataclass(eq=False, repr=False)
class ListNode:
    val: int
    next: object = None     # the next ListNode, or None at the end of the list

    def __repr__(self):
        return f"ListNode({self.val})"

def build_list(values):
    """Build a linked list from a Python list and return the head (None if empty)."""
    head = None
    for v in reversed(values):
        head = ListNode(v, head)
    return head

def list_to_python(head, limit=100_000):
    """Walk a linked list and return its values. The limit stops an infinite loop on a cycle."""
    out = []
    while head is not None:
        out.append(head.val)
        head = head.next
        if len(out) > limit:
            raise RuntimeError("more nodes than the limit: is there a cycle?")
    return out

def build_tree(level_order):
    """Build a binary tree from a level-order list where None marks a missing child."""
    if not level_order or level_order[0] is None:
        return None
    root = TreeNode(level_order[0])
    queue = deque([root])
    i = 1
    while queue and i < len(level_order):
        node = queue.popleft()
        if i < len(level_order) and level_order[i] is not None:
            node.left = TreeNode(level_order[i])
            queue.append(node.left)
        i += 1
        if i < len(level_order) and level_order[i] is not None:
            node.right = TreeNode(level_order[i])
            queue.append(node.right)
        i += 1
    return root

def skewed_tree(n, side="left"):
    """A chain of n nodes where every node has only a left (or only a right) child. Built without recursion."""
    root = TreeNode(0)
    cur = root
    for i in range(1, n):
        nxt = TreeNode(i)
        if side == "left":
            cur.left = nxt
        else:
            cur.right = nxt
        cur = nxt
    return root

def draw_sideways(node, depth=0):
    """Print the tree turned 90 degrees: the right subtree is on top, the root is on the left."""
    if node is None:
        return
    draw_sideways(node.right, depth + 1)
    print("    " * depth + str(node.val))
    draw_sideways(node.left, depth + 1)

print(list_to_python(build_list([1, 2, 3])))
draw_sideways(build_tree([5, 3, 8, 1, 4, None, 9]))
```

<!-- output -->
```text
[1, 2, 3]
        9
    8
5
        4
    3
        1
```

The children are annotated as `object` only to keep the annotations simple (in a normal module you would write `"TreeNode | None"`). `dataclass(eq=False, repr=False)` is deliberate. The default `repr` of a dataclass prints its children, which for a 10,000-node chain would recurse 10,000 levels deep and crash. The default `eq` compares children field by field (also recursive); with `eq=False` two nodes are equal only if they are the very same object, which is what we want for `is` checks and sets.

---

# Level 1: Foundations

Goal: know what a linked list and a tree are, think of recursion as "solve for the children, then combine", and keep depth in edges and in nodes apart.

## 1.1 A linked list, drawn and built

A linked list is a chain of boxes. Each box has two parts: a value and an arrow to the next box. The last arrow points to nothing (`None`). You only keep the first box, the **head**; to reach anything else you follow arrows.

```text
head
  |
  v
[1 | *]--->[2 | *]--->[3 | *]--->[4 | None]
```

```python
head = build_list([1, 2, 3, 4])
print(head, head.next, head.next.next.next)
print(list_to_python(head))

# Walk the list by hand: this loop is the pattern behind every linked-list problem.
node = head
steps = 0
while node is not None:
    steps += 1
    node = node.next
print("length:", steps)
```

<!-- output -->
```text
ListNode(1) ListNode(2) ListNode(4)
[1, 2, 3, 4]
length: 4
```

Three facts. The list is only reachable through `head`. A node cannot go backwards (a singly linked list has no `prev`). And `None` is a legal list: the **empty list**. Almost every bug in this topic comes from forgetting one of those facts.

## 1.2 A tree, drawn and built

A binary tree is like a family tree where each person has at most two children, called left and right.

```text
        5
       / \
      3   8
     / \   \
    1   4   9
```

Edges are the lines: 5-3, 5-8, 3-1, 3-4, 8-9. That is 5 edges for 6 nodes (always nodes minus one). Leaves are 1, 4 and 9. The longest path from the root is 5-3-1 (or 5-3-4 or 5-8-9): 3 nodes, 2 edges.

```python
root = build_tree([5, 3, 8, 1, 4, None, 9])
print("root:", root, " left:", root.left, " right:", root.right)
print("8 has left child:", root.right.left, " right child:", root.right.right)
draw_sideways(root)
```

<!-- output -->
```text
root: TreeNode(5)  left: TreeNode(3)  right: TreeNode(8)
8 has left child: None  right child: TreeNode(9)
        9
    8
5
        4
    3
        1
```

The sideways drawing shows the same tree turned 90 degrees counterclockwise: the root (5) is at the left edge, the top branch is the right subtree (8 with its right child 9) and the bottom branch is the left subtree (3 with children 1 and 4).

## 1.3 Recursion: solve for the children, then combine

Trees are naturally recursive. A tree is either empty, or a node with a left tree and a right tree. So a question about a tree can be answered with the same question about its two subtrees, plus a little combining step. The recipe has three parts:

1. **Base case:** what is the answer for an empty tree (`None`)?
2. **Recursive step:** assume the function works on `node.left` and `node.right`. Ask it.
3. **Combine:** build the answer for `node` from those two answers.

Count the nodes: an empty tree has 0; otherwise it is 1 (this node) plus the count of the left tree plus the count of the right tree. Sum the values: the same shape with `node.val` instead of 1.

```python
def count_nodes(node):
    if node is None:                       # base case
        return 0
    return 1 + count_nodes(node.left) + count_nodes(node.right)

def sum_values(node):
    if node is None:
        return 0
    return node.val + sum_values(node.left) + sum_values(node.right)

print("nodes:", count_nodes(root), " sum:", sum_values(root))

# A trace on a 3-node tree, so you can watch the calls and returns.
def sum_traced(node, depth=0):
    pad = "  " * depth
    if node is None:
        print(f"{pad}None -> 0")
        return 0
    print(f"{pad}visit {node.val}")
    left = sum_traced(node.left, depth + 1)
    right = sum_traced(node.right, depth + 1)
    print(f"{pad}return {node.val} + {left} + {right} = {node.val + left + right}")
    return node.val + left + right

sum_traced(build_tree([2, 1, 3]))
```

<!-- output -->
```text
nodes: 6  sum: 30
visit 2
  visit 1
    None -> 0
    None -> 0
  return 1 + 0 + 0 = 1
  visit 3
    None -> 0
    None -> 0
  return 3 + 0 + 0 = 3
return 2 + 1 + 3 = 6
```

Check the first line by hand: the tree has 6 nodes and the values 5+3+8+1+4+9 = 30. In the trace, each `visit` goes down and each `return` comes back up with the answer for that subtree. Notice that the children are answered **before** the parent can finish. That order (children first) is what "combine" means.

## 1.4 Depth in edges versus in nodes

There are two common conventions for "the depth of a tree", and interviewers use both. Settle it by asking, and define it out loud.

```python
def depth_in_nodes(node):
    if node is None:
        return 0
    return 1 + max(depth_in_nodes(node.left), depth_in_nodes(node.right))

def depth_in_edges(node):
    if node is None:
        return -1                           # the empty tree has no edges and no nodes: -1 keeps the formula uniform
    return 1 + max(depth_in_edges(node.left), depth_in_edges(node.right))

cases = {
    "empty tree": None,
    "single node": TreeNode(1),
    "root with one child": build_tree([1, 2]),
    "the 6-node tree above": root,
}
for name, tree in cases.items():
    print(f"{name:24s} nodes={depth_in_nodes(tree)}  edges={depth_in_edges(tree)}")
```

<!-- output -->
```text
empty tree               nodes=0  edges=-1
single node              nodes=1  edges=0
root with one child      nodes=2  edges=1
the 6-node tree above    nodes=3  edges=2
```

For a single node the answer is 1 in nodes and 0 in edges; for the empty tree 0 and -1 (some definitions say 0 edges for an empty tree, which is why you ask). The relation is always `edges = nodes - 1` for a non-empty tree. For the 6-node tree: 3 nodes, 2 edges.

> Note: the shape of the two functions is identical. Only the base case differs (`0` versus `-1`). If you keep that sentence in mind you can switch conventions in seconds.

## Level 1 self-check

- Can you draw a tree and a linked list in text and say which pointer each arrow represents?
- Can you name the three parts of a recursive solution (base case, recursive step, combine)?
- Can you say the depth of a single-node tree in nodes and in edges?
- Can you explain why a linked list is reachable only through its head?

---

# Level 2: Working practitioner

Goal: write max depth three ways (recursive, iterative DFS with a stack, BFS by levels), reverse a linked list iteratively and recursively and step through the pointers, and test the edge cases.

## 2.1 Recursive max depth

The function from 1.4 is the standard answer. Test it on the usual edge cases, written as assertions so the checks are executable.

```python
def max_depth(node):
    if node is None:
        return 0
    return 1 + max(max_depth(node.left), max_depth(node.right))

chain3 = build_tree([1, 2, None, 3])             # 1 -> left 2 -> left 3
tests = {
    "empty": (None, 0),
    "single node": (TreeNode(1), 1),
    "left chain of 3": (chain3, 3),
    "balanced 7 nodes": (build_tree([1, 2, 3, 4, 5, 6, 7]), 3),
    "the 6-node tree": (root, 3),
}
for name, (tree, expected) in tests.items():
    got = max_depth(tree)
    assert got == expected, (name, got, expected)
    print(f"{name:20s} -> {got}")
```

<!-- output -->
```text
empty                -> 0
single node          -> 1
left chain of 3      -> 3
balanced 7 nodes     -> 3
the 6-node tree      -> 3
```

All the assertions pass. Always include the empty tree, a single node, a chain (a skewed tree) and a balanced tree in your tests: they correspond to the base case, the smallest recursion, the deepest recursion and the typical case.

## 2.2 Iterative DFS with an explicit stack

Recursion uses Python's call stack. You can do the same traversal with your own stack: keep a list of nodes still to visit, together with each node's depth. Pop one, record its depth, push its children.

```python
def max_depth_dfs(root):
    if root is None:
        return 0
    stack = [(root, 1)]                    # (node, depth in nodes)
    best = 0
    while stack:
        node, depth = stack.pop()          # LIFO: take the most recently pushed node
        best = max(best, depth)
        if node.right is not None:
            stack.append((node.right, depth + 1))
        if node.left is not None:
            stack.append((node.left, depth + 1))
    return best

def preorder_iter(root):
    """Visit node, then left subtree, then right subtree, without recursion."""
    out, stack = [], ([root] if root else [])
    while stack:
        node = stack.pop()
        out.append(node.val)
        if node.right:
            stack.append(node.right)       # push right first so left is popped first
        if node.left:
            stack.append(node.left)
    return out

print("max depth (stack):", max_depth_dfs(root))
print("preorder:", preorder_iter(root))
```

<!-- output -->
```text
max depth (stack): 3
preorder: [5, 3, 1, 4, 8, 9]
```

Preorder on the 6-node tree gives 5, 3, 1, 4, 8, 9: root first, then the entire left subtree, then the right subtree. We push the right child **before** the left child because a stack returns the last item first; pushing in that order means the left child comes out first.

Here is the stack, step by step, on the 3-node tree `[2, 1, 3]`:

```python
def max_depth_dfs_traced(root):
    stack, best, step = [(root, 1)], 0, 0
    while stack:
        step += 1
        node, depth = stack.pop()
        best = max(best, depth)
        print(f"step {step}: pop {node.val} (depth {depth}); stack was {[(n.val, d) for n, d in stack + [(node, depth)]]}")
        if node.right:
            stack.append((node.right, depth + 1))
        if node.left:
            stack.append((node.left, depth + 1))
    return best

print("answer:", max_depth_dfs_traced(build_tree([2, 1, 3])))
```

<!-- output -->
```text
step 1: pop 2 (depth 1); stack was [(2, 1)]
step 2: pop 1 (depth 2); stack was [(3, 2), (1, 2)]
step 3: pop 3 (depth 2); stack was [(3, 2)]
answer: 2
```

Each line shows the stack before the pop (the last element is the one popped). It starts with the root only. After popping 2, the children 3 and 1 are pushed; 1 is popped first, then 3. The maximum depth is 2 nodes.

## 2.3 BFS by levels

Breadth-first search visits all nodes at depth 1, then all at depth 2, and so on. Use a queue. The trick for processing **one level at a time** is to take a snapshot of the queue's size at the start of each round and process exactly that many nodes.

```python
def levels(root):
    if root is None:
        return []
    out, queue = [], deque([root])
    while queue:
        level = []
        for _ in range(len(queue)):        # snapshot: only the nodes already in the queue are this level
            node = queue.popleft()
            level.append(node.val)
            if node.left:
                queue.append(node.left)
            if node.right:
                queue.append(node.right)
        out.append(level)
    return out

lv = levels(root)
print(lv)
print("max depth = number of levels:", len(lv))
print("widest level:", max(len(level) for level in lv))
print(levels(None), levels(TreeNode(7)))
```

<!-- output -->
```text
[[5], [3, 8], [1, 4, 9]]
max depth = number of levels: 3
widest level: 3
[] [[7]]
```

The levels of our tree are `[[5], [3, 8], [1, 4, 9]]`: three levels, so depth 3 in nodes; the widest level has 3 nodes. The depth is just the number of rounds of the outer `while` loop. DFS uses space proportional to the height, BFS proportional to the width; for a bushy tree DFS is lighter, for a skewed one BFS is lighter.

## 2.4 Reversing a linked list, iteratively

To reverse a list `1 -> 2 -> 3 -> 4` we make every arrow point backwards: `4 -> 3 -> 2 -> 1`. We cannot change all arrows at once; we walk the list and flip one arrow per step. We need three variables:

- `curr`: the node we are processing now.
- `prev`: the node just before it (already reversed), initially `None`.
- `nxt`: a saved reference to `curr.next`, because as soon as we flip `curr.next` we would otherwise lose the rest of the list.

Each iteration does four things, in this order:

```text
1. nxt = curr.next     save the rest of the list before we cut the arrow
2. curr.next = prev    flip the arrow: point backwards
3. prev = curr         the reversed part grows by one node
4. curr = nxt          move forward into the unprocessed part
```

The **invariant** is what makes it correct: at the start of every iteration, `prev` is the head of a reversed list containing the nodes already processed, and `curr` is the head of the untouched remaining list. The two lists share no nodes, and together they contain every node. When `curr` is `None` the remaining list is empty, so `prev` is the head of the fully reversed list.

```python
def reverse_list(head):
    prev, curr = None, head
    while curr is not None:
        nxt = curr.next
        curr.next = prev
        prev = curr
        curr = nxt
    return prev                            # NOT head: head is now the tail of the reversed list

def val(node):
    return "None" if node is None else node.val

def chain(node):
    return "->".join(str(v) for v in list_to_python(node)) + "->None" if node else "None"

def reverse_list_verbose(head):
    n = len(list_to_python(head))
    prev, curr, it = None, head, 0
    while curr is not None:
        it += 1
        print(f"iteration {it}: prev={val(prev)}, curr={val(curr)}")
        nxt = curr.next;       print(f"   nxt = curr.next   -> nxt = {val(nxt)}")
        curr.next = prev;      print(f"   curr.next = prev  -> {curr.val}.next = {val(prev)}")
        prev = curr;           print(f"   prev = curr       -> prev = {val(prev)}")
        curr = nxt;            print(f"   curr = nxt        -> curr = {val(curr)}")
        print(f"   reversed part: {chain(prev)}   |   remaining: {chain(curr)}")
        assert len(list_to_python(prev)) + len(list_to_python(curr)) == n     # the invariant: nothing lost
    return prev

new_head = reverse_list_verbose(build_list([1, 2, 3, 4]))
print("result:", list_to_python(new_head))
```

<!-- output -->
```text
iteration 1: prev=None, curr=1
   nxt = curr.next   -> nxt = 2
   curr.next = prev  -> 1.next = None
   prev = curr       -> prev = 1
   curr = nxt        -> curr = 2
   reversed part: 1->None   |   remaining: 2->3->4->None
iteration 2: prev=1, curr=2
   nxt = curr.next   -> nxt = 3
   curr.next = prev  -> 2.next = 1
   prev = curr       -> prev = 2
   curr = nxt        -> curr = 3
   reversed part: 2->1->None   |   remaining: 3->4->None
iteration 3: prev=2, curr=3
   nxt = curr.next   -> nxt = 4
   curr.next = prev  -> 3.next = 2
   prev = curr       -> prev = 3
   curr = nxt        -> curr = 4
   reversed part: 3->2->1->None   |   remaining: 4->None
iteration 4: prev=3, curr=4
   nxt = curr.next   -> nxt = None
   curr.next = prev  -> 4.next = 3
   prev = curr       -> prev = 4
   curr = nxt        -> curr = None
   reversed part: 4->3->2->1->None   |   remaining: None
result: [4, 3, 2, 1]
```

Read the printout as a movie. In iteration 1, `nxt` saves node 2, node 1's arrow is cut to `None` (it becomes the tail of the reversed list), `prev` becomes 1, `curr` becomes 2. The state line then shows the reversed part `1->None` and the remaining `2->3->4->None`. Each iteration moves one node from the right list to the front of the left list. The assertion proves the invariant at every step (no node is lost), and the loop ends with `curr` equal to `None` and `prev` equal to node 4, the new head: `4->3->2->1->None`.

## 2.5 Reversing a linked list, recursively

The recursive idea: reverse the list that starts at `head.next`, then put `head` at the end of that reversed list.

```text
head -> [rest]            1 -> 2 -> 3
reverse(rest) returns     3 -> 2          (new head is 3; node 2 is its tail)
then:  head.next.next = head    makes 2 -> 1
       head.next = None         makes 1 the tail
result:                   3 -> 2 -> 1 -> None
```

```python
def reverse_list_rec(head):
    if head is None or head.next is None:     # base: empty list or a single node is already reversed
        return head
    new_head = reverse_list_rec(head.next)    # reverse everything after head; new_head is the last node of the original
    head.next.next = head                     # the node after head must now point back to head
    head.next = None                          # head becomes the tail
    return new_head

def reverse_traced(head, depth=0):
    pad = "  " * depth
    print(f"{pad}reverse({val(head)})")
    if head is None or head.next is None:
        print(f"{pad}  base case, return {val(head)}")
        return head
    new_head = reverse_traced(head.next, depth + 1)
    head.next.next = head
    head.next = None
    print(f"{pad}  after fixing {head.val}: list from new head = {chain(new_head)}")
    return new_head

res = reverse_traced(build_list([1, 2, 3]))
print("result:", list_to_python(res))
print("recursive:", list_to_python(reverse_list_rec(build_list([1, 2, 3, 4]))))
```

<!-- output -->
```text
reverse(1)
  reverse(2)
    reverse(3)
      base case, return 3
    after fixing 2: list from new head = 3->2->None
  after fixing 1: list from new head = 3->2->1->None
result: [3, 2, 1]
recursive: [4, 3, 2, 1]
```

Notice that `new_head` never changes as the recursion unwinds. It is the original last node (3), returned unchanged through every level; each level only appends its own node to the tail of the reversed list. The recursive version is shorter but uses one stack frame per node, which matters in Level 3.

## 2.6 Edge cases, tested

For linked lists the edge cases are: empty, one node, two nodes (the smallest case where a flip happens), and a longer list. For trees: empty, one node, skewed left, skewed right, and balanced.

```python
for values in ([], [1], [1, 2], [1, 2, 3, 4, 5]):
    assert list_to_python(reverse_list(build_list(values))) == values[::-1]
    assert list_to_python(reverse_list_rec(build_list(values))) == values[::-1]
    print(f"{values!s:18s} -> {list_to_python(reverse_list(build_list(values)))}")

for name, tree in [("empty", None), ("single", TreeNode(1)), ("left chain 5", skewed_tree(5, "left")),
                   ("right chain 5", skewed_tree(5, "right")), ("balanced 7", build_tree(list(range(1, 8))))]:
    d_rec, d_dfs, d_bfs = max_depth(tree), max_depth_dfs(tree), len(levels(tree))
    assert d_rec == d_dfs == d_bfs
    print(f"{name:14s} recursive={d_rec} stack={d_dfs} levels={d_bfs}")
```

<!-- output -->
```text
[]                 -> []
[1]                -> [1]
[1, 2]             -> [2, 1]
[1, 2, 3, 4, 5]    -> [5, 4, 3, 2, 1]
empty          recursive=0 stack=0 levels=0
single         recursive=1 stack=1 levels=1
left chain 5   recursive=5 stack=5 levels=5
right chain 5  recursive=5 stack=5 levels=5
balanced 7     recursive=3 stack=3 levels=3
```

The three tree algorithms agree on every shape, and the list reversal matches Python's `values[::-1]` for every size. When two independent methods agree, you have strong evidence of correctness; that is the cheap way to test live.

## 2.7 Warnings

### Warning 1: losing the next pointer

The most common mistake is to flip the arrow before saving where it pointed:

```python
def reverse_lost_next(head):
    prev, curr = None, head
    while curr is not None:
        curr.next = prev          # WRONG: overwrote the only link to the rest of the list
        prev = curr
        curr = curr.next          # now curr.next is prev, so we step backwards and the loop ends
    return prev

print(list_to_python(reverse_lost_next(build_list([1, 2, 3, 4]))))
```

<!-- output -->
```text
[1]
```

The result is `[1]`: nodes 2, 3 and 4 are unreachable. After `curr.next = prev`, the original `next` of node 1 was gone, so `curr = curr.next` moved to `None` and the loop stopped. The fix is to save `nxt = curr.next` **first** (step 1 of the recipe), and to use `nxt` to advance.

### Warning 2: off-by-one between edges and nodes

You promised "depth in nodes" (a single node has depth 1), but wrote the leaf base case from the edges convention (a leaf has depth 0):

```python
def depth_wrong(node):
    if node is None:
        return 0
    if node.left is None and node.right is None:
        return 0                          # WRONG for nodes: a leaf is one node on the path, not zero
    return 1 + max(depth_wrong(node.left), depth_wrong(node.right))

for name, tree in [("empty", None), ("single node", TreeNode(1)), ("left chain of 3", skewed_tree(3)), ("6-node tree", root)]:
    print(f"{name:16s} wrong={depth_wrong(tree)}  nodes={depth_in_nodes(tree)}  edges={depth_in_edges(tree)}")
```

<!-- output -->
```text
empty            wrong=0  nodes=0  edges=-1
single node      wrong=0  nodes=1  edges=0
left chain of 3  wrong=2  nodes=3  edges=2
6-node tree      wrong=2  nodes=3  edges=2
```

Against the promised nodes convention every non-empty tree is off by exactly one (single node: 0 instead of 1; chain of 3: 2 instead of 3; the 6-node tree: 2 instead of 3). The function is also not a correct edges version, because it returns 0 for the empty tree where the edges convention says -1. It is a hybrid that matches neither. The fix is to decide first ("depth counted in nodes or edges?"), write the base case for `None` that matches (0 for nodes, -1 for edges), and always test the single-node case, whose answer is 1 in one convention and 0 in the other.

### Warning 3: returning the wrong head

After the loop, `head` still points to the **original first node**, which is now the tail of the reversed list. Returning it gives a list of one node:

```python
def reverse_wrong_head(head):
    prev, curr = None, head
    while curr is not None:
        nxt = curr.next
        curr.next = prev
        prev = curr
        curr = nxt
    return head                         # WRONG: head is now the tail

print(list_to_python(reverse_wrong_head(build_list([1, 2, 3]))))
print(list_to_python(reverse_list(build_list([1, 2, 3]))))
```

<!-- output -->
```text
[1]
[3, 2, 1]
```

The wrong version prints `[1]`, the correct one `[3, 2, 1]`. Returning `curr` would be wrong too: `curr` is `None` when the loop ends. The correct return value is `prev`. The invariant explains why: at exit the remaining list is empty and `prev` is the head of everything.

## Level 2 self-check

- Can you write recursive, stack-based and queue-based max depth and say what data structure each uses?
- Can you list the four steps of an iterative list reversal in order and say what goes wrong if you swap steps 1 and 2?
- Can you state the invariant of the reversal loop?
- Can you list the edge cases for list reversal and for max depth?
- Can you explain why `prev` and not `head` or `curr` is returned?

---

# Level 3: Senior / Lead

Goal: state complexity precisely (and measure it), handle Python's recursion limit, rehearse four common follow-ups, and narrate the solution the way interviewers like.

## 3.1 Complexity, and measuring it

- **Max depth (any traversal):** time \(O(n)\), because each node is visited once. Space is \(O(h)\) for the recursion or the explicit DFS stack, where \(h\) is the height: about \(\log_2 n\) for a balanced tree, up to \(n\) for a skewed one. BFS uses \(O(w)\), where \(w\) is the widest level.
- **Iterative list reversal:** time \(O(n)\), extra space \(O(1)\): three pointers.
- **Recursive list reversal:** time \(O(n)\), but space \(O(n)\) because there is one stack frame per node.

Measure rather than assert. This code counts the calls and the deepest stack for the recursive depth function on a balanced tree and on a skewed tree of the same size, and the widest BFS level.

```python
def depth_with_stats(tree_root):
    stats = {"calls": 0, "max_stack": 0}
    def go(node, stack):
        stats["calls"] += 1
        stats["max_stack"] = max(stats["max_stack"], stack)
        if node is None:
            return 0
        return 1 + max(go(node.left, stack + 1), go(node.right, stack + 1))
    return go(tree_root, 1), stats

def widest_level(tree_root):
    return max((len(level) for level in levels(tree_root)), default=0)

rows = []
for n in (15, 127, 511):
    balanced = build_tree(list(range(n)))            # level-order values, no gaps: a complete tree
    skew = skewed_tree(n)
    for name, tree in (("balanced", balanced), ("skewed", skew)):
        depth, stats = depth_with_stats(tree)
        rows.append((n, name, depth, stats["calls"], stats["max_stack"], widest_level(tree)))
print(f"{'n':>4} {'shape':9} {'depth':>5} {'calls':>6} {'max stack':>9} {'widest level':>12}")
for r in rows:
    print(f"{r[0]:>4} {r[1]:9} {r[2]:>5} {r[3]:>6} {r[4]:>9} {r[5]:>12}")
```

<!-- output -->
```text
   n shape     depth  calls max stack widest level
  15 balanced      4     31         5            8
  15 skewed       15     31        16            1
 127 balanced      7    255         8           64
 127 skewed      127    255       128            1
 511 balanced      9   1023        10          256
 511 skewed      511   1023       512            1
```

Read the table. The number of calls is \(2n+1\) in every case (each of the \(n\) nodes makes two calls on its children, and each `None` child is one call too), so time is linear whatever the shape. The maximum stack depth is the height plus one: tiny for the balanced tree (5 for 15 nodes, 10 for 511), huge for the skewed tree (512 frames for 511 nodes: one per node plus one for the final `None` call). The widest level shows BFS memory: large for the balanced tree, 1 for the chain. That is the practical meaning of \(O(h)\) versus \(O(w)\).

## 3.2 Python's recursion limit

Python caps the call stack depth to protect the interpreter from a crash. The default limit is usually 1,000 frames.

```python
print("recursion limit:", sys.getrecursionlimit())
small = skewed_tree(500)
print("recursive depth of a 500-node chain:", max_depth(small))
```

<!-- output -->
```text
recursion limit: 1000
recursive depth of a 500-node chain: 500
```

A chain of 500 nodes is fine. A chain of 10,000 nodes is not (see Warning 1 below for the reproduction). Two honest options exist when you meet deep inputs:

1. **Make the algorithm iterative.** An explicit stack lives on the heap, which is limited only by memory, so depth 10,000 or 10 million is fine. This is the correct answer in an interview.
2. **Raise the limit** with `sys.setrecursionlimit`. This is risky: Python's frames use the C stack too, and a high limit can crash the whole process instead of raising a clean error. Mention it, but do not rely on it.

```python
# skip
# Not executed in this lesson: raising the limit may crash the interpreter on very deep recursion.
sys.setrecursionlimit(50_000)
```

## 3.3 Four variants to rehearse, with solutions

### Variant 1: reverse a sublist between positions

Reverse the nodes from position `left` to position `right` (1-indexed) in one pass and leave the rest alone. Example: `1,2,3,4,5` with `left=2, right=4` becomes `1,4,3,2,5`. The new idea is a **dummy node** placed before the head, so that the case `left = 1` (where the head changes) is no longer special.

```python
def reverse_between(head, left, right):
    dummy = ListNode(0, head)
    before = dummy
    for _ in range(left - 1):               # stop at the node just before the segment
        before = before.next
    prev, curr = None, before.next          # the segment starts at before.next
    for _ in range(right - left + 1):       # the standard reversal, limited to the segment length
        nxt = curr.next
        curr.next = prev
        prev = curr
        curr = nxt
    # before.next is still the segment's first node, which is now the segment's tail
    before.next.next = curr                 # connect the tail to the node after the segment
    before.next = prev                      # connect the node before the segment to the new segment head
    return dummy.next

import random
random.seed(0)
print(list_to_python(reverse_between(build_list([1, 2, 3, 4, 5]), 2, 4)))
print(list_to_python(reverse_between(build_list([1, 2, 3, 4, 5]), 1, 3)))       # head changes
print(list_to_python(reverse_between(build_list([1, 2, 3, 4, 5]), 3, 3)))       # one node: unchanged
print(list_to_python(reverse_between(build_list([1, 2, 3, 4, 5]), 1, 5)))       # whole list
for _ in range(200):                        # compare with a list-slicing reference on random inputs
    n = random.randint(1, 9)
    vals = list(range(n))
    a = random.randint(1, n)
    b = random.randint(a, n)
    expected = vals[:a - 1] + vals[a - 1:b][::-1] + vals[b:]
    assert list_to_python(reverse_between(build_list(vals), a, b)) == expected
print("200 random cases match the reference")
```

<!-- output -->
```text
[1, 4, 3, 2, 5]
[3, 2, 1, 4, 5]
[1, 2, 3, 4, 5]
[5, 4, 3, 2, 1]
200 random cases match the reference
```

The four printed lines cover the middle segment, a segment that includes the head, a segment of one node, and the whole list. The dummy node makes the second one work with the same code. Complexity: \(O(n)\) time, \(O(1)\) space.

### Variant 2: detect a cycle (Floyd's tortoise and hare)

A list has a cycle if following `next` never reaches `None`. Use two pointers: `slow` moves one step, `fast` moves two. If there is no cycle `fast` reaches the end. If there is a cycle, `fast` laps `slow` inside the loop and they meet, because the gap between them shrinks by one each step.

```python
def has_cycle(head):
    slow = fast = head
    while fast is not None and fast.next is not None:
        slow = slow.next
        fast = fast.next.next
        if slow is fast:                    # identity, not value equality
            return True
    return False

def cycle_start(head):
    """Return the node where the cycle begins, or None. Phase 2 of Floyd's algorithm."""
    slow = fast = head
    while fast is not None and fast.next is not None:
        slow, fast = slow.next, fast.next.next
        if slow is fast:
            slow = head
            while slow is not fast:
                slow, fast = slow.next, fast.next
            return slow
    return None

def make_cycle(values, back_to):
    head = build_list(values)
    nodes = []
    node = head
    while node:
        nodes.append(node)
        node = node.next
    if back_to is not None:
        nodes[-1].next = nodes[back_to]
    return head, nodes

h, nodes = make_cycle([10, 11, 12, 13, 14], back_to=2)
print("cycle:", has_cycle(h), " starts at value", cycle_start(h).val)
h2, _ = make_cycle([10, 11, 12], back_to=None)
print("no cycle:", has_cycle(h2), cycle_start(h2))
print("empty:", has_cycle(None), " single node:", has_cycle(ListNode(1)))
for n in range(1, 12):                      # every possible start position, every length
    for k in range(n):
        hh, nn = make_cycle(list(range(n)), back_to=k)
        assert has_cycle(hh) and cycle_start(hh) is nn[k]
print("all (length, start) pairs verified")
```

<!-- output -->
```text
cycle: True  starts at value 12
no cycle: False None
empty: False  single node: False
all (length, start) pairs verified
```

Why the second phase works: if the head is a distance `a` from the cycle start, and the meeting point is `b` steps into the cycle, then the distance from the meeting point forward around the cycle to the cycle start equals `a` modulo the cycle length, so one pointer from the head and one from the meeting point, both moving one step at a time, meet at the start. The brute-force loop above checks every shape up to 11 nodes. Complexity: \(O(n)\) time, \(O(1)\) space (the alternative with a `set` of seen nodes is also \(O(n)\) time but \(O(n)\) space).

### Variant 3: is the tree balanced?

A tree is **height-balanced** if at every node the heights of the left and right subtrees differ by at most 1. The naive solution computes the height of both subtrees at every node, which repeats work. The efficient solution computes the height bottom-up and uses a sentinel (-1) to signal "unbalanced" so that the answer comes in a single pass.

```python
def is_balanced_naive(node, counter):
    def height(n):
        counter["calls"] += 1
        return 0 if n is None else 1 + max(height(n.left), height(n.right))
    if node is None:
        return True
    return (abs(height(node.left) - height(node.right)) <= 1
            and is_balanced_naive(node.left, counter) and is_balanced_naive(node.right, counter))

def is_balanced(node, counter):
    def check(n):
        counter["calls"] += 1
        if n is None:
            return 0
        lh = check(n.left)
        if lh == -1:
            return -1                       # already unbalanced below: stop early
        rh = check(n.right)
        if rh == -1 or abs(lh - rh) > 1:
            return -1
        return 1 + max(lh, rh)
    return check(node) != -1

for name, tree in [("empty", None), ("single", TreeNode(1)), ("balanced 7", build_tree(list(range(7)))),
                   ("chain of 3", skewed_tree(3)), ("6-node tree", root)]:
    c1, c2 = {"calls": 0}, {"calls": 0}
    a, b = is_balanced_naive(tree, c1), is_balanced(tree, c2)
    assert a == b
    print(f"{name:12s} balanced={b}")

perfect = build_tree(list(range(1023)))
c1, c2 = {"calls": 0}, {"calls": 0}
is_balanced_naive(perfect, c1)
is_balanced(perfect, c2)
print("perfect tree of 1023 nodes: height calls naive =", c1["calls"], " bottom-up calls =", c2["calls"])
```

<!-- output -->
```text
empty        balanced=True
single       balanced=True
balanced 7   balanced=True
chain of 3   balanced=False
6-node tree  balanced=True
perfect tree of 1023 nodes: height calls naive = 18434  bottom-up calls = 2047
```

The two versions agree on every example (the chain of three is not balanced: at the root the left subtree has height 2 and the right has height 0). On a perfect tree of 1,023 nodes the naive version makes about nine times more calls, because it recomputes the heights of lower subtrees at every ancestor (roughly \(O(n\log n)\) work on a balanced tree), while the bottom-up version visits each node once: \(O(n)\) time, \(O(h)\) space. This "return a sentinel to short-circuit" pattern appears in many tree problems.

### Variant 4: depth of an n-ary tree

Now a node can have any number of children, stored in a list. The recursion generalizes: the depth of a node is 1 plus the maximum depth over all children, and a node with no children has depth 1.

```python
@dataclass(eq=False, repr=False)
class NaryNode:
    val: int
    children: list

def depth_nary(node):
    if node is None:
        return 0
    if not node.children:
        return 1
    return 1 + max(depth_nary(child) for child in node.children)

def depth_nary_bfs(node):
    if node is None:
        return 0
    depth, queue = 0, deque([node])
    while queue:
        depth += 1
        for _ in range(len(queue)):
            current = queue.popleft()
            queue.extend(current.children)
    return depth

tree = NaryNode(1, [NaryNode(2, [NaryNode(5, []), NaryNode(6, [NaryNode(9, [])])]), NaryNode(3, []), NaryNode(4, [NaryNode(7, [])])])
print(depth_nary(tree), depth_nary_bfs(tree), depth_nary(NaryNode(1, [])), depth_nary(None))
```

<!-- output -->
```text
4 4 1 0
```

The longest path is 1-2-6-9 with 4 nodes, and both implementations agree. The binary tree is the special case with two children. The BFS version uses the same level-snapshot trick as in 2.3 and never recurses.

## 3.4 How to narrate your solution

Interviewers grade the thinking at least as much as the code. Use the same four beats every time, in this order:

1. **Edge cases and definitions (30 seconds).** "Can the input be empty? Is depth counted in nodes or edges? Can the list contain a cycle? Are values unique?" Write the answers as comments or a small test list.
2. **The invariant or the recursive idea (30 seconds).** For recursion: "the depth of a node is 1 plus the larger depth of its children; an empty tree has depth 0". For a loop: "`prev` is the head of the reversed prefix; `curr` is the head of the remaining list; they never overlap".
3. **Code, narrating each line.** Say why, not what: "I save `next` first because the next line destroys it."
4. **Dry run on a tiny example, then complexity.** Trace three nodes on the whiteboard, check one edge case, and close with "O(n) time, O(1) extra space".

An example you can say almost word for word, for the list reversal:

> "Edge cases: empty list and a single node return the same list. I will reverse in place with three pointers. Invariant: `prev` heads the already reversed nodes, `curr` heads the rest, and together they hold every node. Each step: save `next`, point `curr` back at `prev`, advance both. When `curr` is `None`, `prev` is the new head. I will dry-run on 1, 2, 3: after step one the reversed part is 1 and the rest is 2, 3; after step two it is 2, 1 and the rest is 3; after step three it is 3, 2, 1 and the rest is empty. Time is O(n), space is O(1). If recursion were required it would use O(n) stack."

You can even turn the invariant into a test, as in 2.4: assert after each step that the lengths of the reversed part and the remaining part add up to `n`. That one line catches the lost-pointer bug immediately.

```python
def reverse_checked(head):
    n = len(list_to_python(head))
    prev, curr = None, head
    while curr is not None:
        nxt = curr.next
        curr.next = prev
        prev, curr = curr, nxt
        assert len(list_to_python(prev)) + len(list_to_python(curr)) == n, "invariant broken"
    return prev

print(list_to_python(reverse_checked(build_list(list(range(8))))))
```

<!-- output -->
```text
[7, 6, 5, 4, 3, 2, 1, 0]
```

## 3.5 Warnings

### Warning 1: the recursion limit on a 10,000-node tree

The recursive solution is correct and fails on a deep input. Build a skewed tree of 10,000 nodes (iteratively, since building it recursively would fail too) and call the recursive function:

```python
# raises
big = skewed_tree(10_000)
print(max_depth(big))
```

<!-- output -->
```text
RecursionError: maximum recursion depth exceeded
```

Python raises `RecursionError` because the chain needs about 10,000 nested calls and the limit is about 1,000. The same thing happens to the recursive list reversal on a 10,000-node list:

```python
# raises
reverse_list_rec(build_list(list(range(10_000))))
```

<!-- output -->
```text
RecursionError: maximum recursion depth exceeded
```

The fix is to use the iterative versions, whose depth is limited by memory, not by the call stack:

```python
big = skewed_tree(10_000)
print("iterative DFS :", max_depth_dfs(big))
print("BFS levels    :", len(levels(big)))
long_list = build_list(list(range(10_000)))
print("iterative reverse, first 5 values:", list_to_python(reverse_list(long_list))[:5])
```

<!-- output -->
```text
iterative DFS : 10000
BFS levels    : 10000
iterative reverse, first 5 values: [9999, 9998, 9997, 9996, 9995]
```

The iterative DFS and BFS both return 10,000, and the iterative reversal handles 10,000 nodes without difficulty. In an interview, writing the recursive version first and then saying "if depth could be large I would switch to an explicit stack" is a strong move.

### Warning 2: reversing in place destroys your input

Both reversals mutate the nodes. If you test by comparing the result to the original list, the original is already gone:

```python
original = build_list([1, 2, 3])
reversed_head = reverse_list(original)
print("reversed:", list_to_python(reversed_head))
print("original head now sees:", list_to_python(original))
```

<!-- output -->
```text
reversed: [3, 2, 1]
original head now sees: [1]
```

After the reversal, the variable `original` still points at node 1, which is now the tail, so walking from it shows only `[1]`. Any code, or any test, that expects the original list to be unchanged breaks silently. The fix: say "this reverses in place" out loud, take a copy of the values before the call when you need them for a test (`before = list_to_python(head)`), or build a new list instead (O(n) extra space) when callers must keep the original.

### Warning 3: traversing a list that has a cycle

A loop `while node: node = node.next` never ends when the list has a cycle. In a live-coding environment that means a frozen process. Protect traversals with a limit, or check for a cycle first:

```python
# raises
h_cycle, _ = make_cycle([1, 2, 3], back_to=0)
print(list_to_python(h_cycle, limit=50))
```

<!-- output -->
```text
RuntimeError: more nodes than the limit: is there a cycle?
```

With the limit the problem fails fast with a clear message; without it the loop would run forever. The fix is Floyd's detector from Variant 2 before you traverse, or a `visited` set of node identities (`id(node)`) if the extra memory is acceptable.

### Warning 4: the repeated-work version of "balanced"

The naive balanced-tree check works and is correct, but it recomputes heights at every ancestor. On the perfect tree of 1,023 nodes it made about 9 times more calls than the bottom-up check (18,434 against 2,047). On a bigger tree the gap grows with the number of levels. Fix: compute the height once, bottom-up, and carry a sentinel (-1) for "unbalanced".

## Level 3 self-check

- Can you state time and space for recursive and iterative max depth, and for both list reversals?
- Can you explain, with the \(2n+1\) calls and the stack-depth table, why a skewed tree breaks the recursive version but a balanced tree does not?
- Can you write reverse-between with a dummy node and say why the dummy is needed?
- Can you explain Floyd's two phases in a sentence each?
- Can you narrate any solution in the four beats: edge cases, invariant, code, dry run?

---

# Say it out loud (60-90 seconds)

"Before I code, two questions: can the input be empty, and do you count depth in nodes or edges? I will use nodes, so an empty tree is zero and a single node is one.

For the tree: the depth of a node is one plus the larger depth of its two children, with zero for an empty child. That is O(n) time because I visit each node once, and O(h) space for the call stack, where h is the height. On a very skewed tree with thousands of nodes Python hits its recursion limit, so I would switch to an explicit stack holding the node and its depth, or to a breadth-first search that counts levels.

For the linked list: I reverse in place with three pointers. The invariant is that prev heads the reversed part, curr heads the rest, and together they hold every node. Each step I save next, point curr back at prev, then advance. When curr is None, prev is the new head, so I return prev, not head. It is O(n) time and O(1) space; the recursive version is O(n) time and O(n) stack. Let me dry-run it on one, two, three... and test empty, one node and two nodes."

---

# Practice ladder

Each solution uses the node classes and helpers defined at the top of the lesson (`TreeNode`, `ListNode`, `build_list`, `build_tree`, `list_to_python`, `skewed_tree`, `levels`, `reverse_list`) and its own data.

## Easy 1: count leaves and sum recursively

Write a recursive function that returns the number of leaves of a binary tree and one that returns the sum of all node values. Check both against an iterative level-order walk.

<details>
<summary>Solution</summary>

```python
def ex1_leaves(node):
    if node is None:
        return 0
    if node.left is None and node.right is None:
        return 1
    return ex1_leaves(node.left) + ex1_leaves(node.right)

def ex1_sum(node):
    return 0 if node is None else node.val + ex1_sum(node.left) + ex1_sum(node.right)

ex1_tree = build_tree([10, 5, 15, 3, 7, None, 18])
ex1_flat = [v for level in levels(ex1_tree) for v in level]
print("leaves:", ex1_leaves(ex1_tree), " sum:", ex1_sum(ex1_tree), " values:", ex1_flat)
assert ex1_leaves(ex1_tree) == 3          # 3, 7 and 18
assert ex1_sum(ex1_tree) == sum(ex1_flat) == 58
assert ex1_leaves(None) == 0 and ex1_leaves(TreeNode(1)) == 1
```

<!-- output -->
```text
leaves: 3  sum: 58  values: [10, 5, 15, 3, 7, 18]
```

</details>

## Easy 2: the middle of a linked list

Return the middle node's value with slow and fast pointers (for an even length, the second of the two middle nodes). Verify against indexing for lengths 1 to 9.

<details>
<summary>Solution</summary>

```python
def ex2_middle(head):
    slow = fast = head
    while fast is not None and fast.next is not None:
        slow = slow.next
        fast = fast.next.next
    return slow.val

for n in range(1, 10):
    vals = list(range(100, 100 + n))
    got = ex2_middle(build_list(vals))
    assert got == vals[n // 2], (n, got)
print("lengths 1..9 match vals[n // 2]; example:", ex2_middle(build_list([1, 2, 3, 4])))
```

<!-- output -->
```text
lengths 1..9 match vals[n // 2]; example: 3
```

</details>

## Medium 1: right side view with BFS

Return the values you would see looking at a binary tree from the right: the last node of each level. Verify on a tree where the right side is hidden by a deeper left branch.

<details>
<summary>Solution</summary>

```python
def ex3_right_view(root_node):
    if root_node is None:
        return []
    out, queue = [], deque([root_node])
    while queue:
        size = len(queue)
        for i in range(size):
            node = queue.popleft()
            if i == size - 1:
                out.append(node.val)
            if node.left:
                queue.append(node.left)
            if node.right:
                queue.append(node.right)
    return out

ex3_tree = build_tree([1, 2, 3, None, 5, None, 4, 6])          # level 3 only has node 6 (left of 5)
print(ex3_right_view(ex3_tree))
assert ex3_right_view(ex3_tree) == [1, 3, 4, 6]
assert ex3_right_view(None) == [] and ex3_right_view(TreeNode(9)) == [9]
assert ex3_right_view(build_tree([1, 2])) == [1, 2]            # the left child is visible when there is no right one
```

<!-- output -->
```text
[1, 3, 4, 6]
```

</details>

## Medium 2: palindrome linked list

Check whether a list reads the same forwards and backwards in O(n) time and O(1) extra space: find the middle, reverse the second half, compare, and verify against a Python list check on random lists.

<details>
<summary>Solution</summary>

```python
def ex4_is_palindrome(head):
    slow = fast = head
    while fast is not None and fast.next is not None:
        slow, fast = slow.next, fast.next.next
    second = reverse_list(slow)               # reverse from the middle onward (this mutates the list)
    a, b = head, second
    ok = True
    while b is not None:                      # the second half is the shorter or equal one
        if a.val != b.val:
            ok = False
            break
        a, b = a.next, b.next
    return ok

import random
random.seed(5)
for _ in range(500):
    vals = [random.randint(0, 2) for _ in range(random.randint(0, 8))]
    assert ex4_is_palindrome(build_list(vals)) == (vals == vals[::-1]), vals
print("500 random lists match; examples:", ex4_is_palindrome(build_list([1, 2, 2, 1])), ex4_is_palindrome(build_list([1, 2, 3])))
```

<!-- output -->
```text
500 random lists match; examples: True False
```

The list is changed by the reversal of the second half. A production version would reverse it back before returning; mention that to the interviewer.

</details>

## Senior 1: lowest common ancestor

Given a binary tree and two values that exist in it, return the value of their lowest common ancestor (the deepest node having both as descendants, where a node counts as its own descendant). Verify with a brute force that compares root-to-node paths.

<details>
<summary>Solution</summary>

```python
def ex5_lca(node, p, q):
    if node is None:
        return None
    if node.val == p or node.val == q:
        return node
    left = ex5_lca(node.left, p, q)
    right = ex5_lca(node.right, p, q)
    if left is not None and right is not None:
        return node                          # p and q are in different subtrees: this node splits them
    return left if left is not None else right

def ex5_path(node, target):
    if node is None:
        return None
    if node.val == target:
        return [node.val]
    for child in (node.left, node.right):
        sub = ex5_path(child, target)
        if sub is not None:
            return [node.val] + sub
    return None

ex5_tree = build_tree([3, 5, 1, 6, 2, 0, 8, None, None, 7, 4])
all_vals = [v for level in levels(ex5_tree) for v in level]
for p in all_vals:
    for q in all_vals:
        path_p, path_q = ex5_path(ex5_tree, p), ex5_path(ex5_tree, q)
        common = [a for a, b in zip(path_p, path_q) if a == b]
        assert ex5_lca(ex5_tree, p, q).val == common[-1], (p, q)
print("LCA(5,1) =", ex5_lca(ex5_tree, 5, 1).val, " LCA(5,4) =", ex5_lca(ex5_tree, 5, 4).val, " LCA(7,4) =", ex5_lca(ex5_tree, 7, 4).val)
print("all", len(all_vals) ** 2, "pairs match the path-based brute force")
```

<!-- output -->
```text
LCA(5,1) = 3  LCA(5,4) = 5  LCA(7,4) = 2
all 81 pairs match the path-based brute force
```

</details>

## Senior 2: reverse nodes in groups of k

Reverse the list `k` nodes at a time; if fewer than `k` nodes remain at the end, leave them as they are. Verify against a slicing reference on random lists and several values of `k`.

<details>
<summary>Solution</summary>

```python
def ex6_reverse_k_group(head, k):
    dummy = ListNode(0, head)
    group_prev = dummy
    while True:
        # Find the k-th node from group_prev; if there are fewer than k nodes left, stop.
        kth = group_prev
        for _ in range(k):
            kth = kth.next
            if kth is None:
                return dummy.next
        group_next = kth.next
        # Reverse the k nodes between group_prev and group_next.
        prev, curr = group_next, group_prev.next
        while curr is not group_next:
            nxt = curr.next
            curr.next = prev
            prev, curr = curr, nxt
        first_of_group = group_prev.next          # this node is now the tail of the reversed group
        group_prev.next = kth                     # kth is now the head of the reversed group
        group_prev = first_of_group

def ex6_reference(vals, k):
    out = []
    for i in range(0, len(vals), k):
        chunk = vals[i:i + k]
        out.extend(chunk[::-1] if len(chunk) == k else chunk)
    return out

import random
random.seed(6)
for _ in range(300):
    n = random.randint(0, 12)
    k = random.randint(1, 5)
    vals = list(range(n))
    assert list_to_python(ex6_reverse_k_group(build_list(vals), k)) == ex6_reference(vals, k), (vals, k)
print("300 random cases match; example k=3:", list_to_python(ex6_reverse_k_group(build_list([1, 2, 3, 4, 5, 6, 7, 8]), 3)))
```

<!-- output -->
```text
300 random cases match; example k=3: [3, 2, 1, 6, 5, 4, 7, 8]
```

</details>

## Explain it to an interviewer

In under a minute: "Why can a correct recursive max-depth function crash on a valid input, and what would you do about it?" Use the words call stack, recursion limit, skewed, explicit stack and O(h).

---

# Cheat sheet

- Ask first: empty input? depth in nodes or edges? cycles? Write them as tests.
- Tree recursion = base case for `None` + answers for `left` and `right` + combine. Max depth: `0` for `None`, then `1 + max(left, right)` (nodes). In edges use `-1` for `None`.
- Complexity: traversal O(n) time; space O(h) for recursion or a DFS stack, O(w) for BFS; skewed tree has h = n.
- Iterative DFS: stack of `(node, depth)`; push right before left to visit left first. BFS by levels: `for _ in range(len(queue))` snapshot with `deque.popleft()`.
- List reversal: `nxt = curr.next; curr.next = prev; prev = curr; curr = nxt`; return `prev`. Invariant: `prev` heads the reversed part, `curr` heads the rest.
- Recursive reversal: `new_head = rev(head.next); head.next.next = head; head.next = None; return new_head`. O(n) stack.
- Python's recursion limit (usually 1,000) breaks recursion on deep skewed inputs; the fix is an explicit stack or BFS, not a bigger limit.
- Reverse between positions: dummy node, walk to the node before the segment, reverse `right - left + 1` nodes, reconnect both ends.
- Cycle: slow/fast pointers meet iff a cycle exists; reset one to the head and step both by one to find the start. O(1) space.
- Balanced tree: compute height bottom-up with a `-1` sentinel; one pass instead of repeating heights.
- n-ary depth: `1 + max(depth(child) for child in children)`, or BFS levels.
- In-place reversal mutates the input: copy values first for tests, and say it out loud.
- Narrate in four beats: edge cases, invariant, code, dry run (then complexity).

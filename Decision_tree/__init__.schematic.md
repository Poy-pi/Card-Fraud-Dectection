# Schematic: `Decision_tree/__init__.py`

Marks `Decision_tree` as an importable package so the separate ensemble scripts can import reusable tree functions.

```mermaid
flowchart LR
    A[import Decision_tree] --> B[initialize package]
    B --> C[model script imports Decision_tree.Decision_tree]
```

Input: Python package import. Output: package namespace. No model fitting or file I/O.
## How to run and modify parameters

**Run:** `No direct run command; imported as `Decision_tree`.`

**Modify:** No runtime parameters. Edit the package exports in `Decision_tree/__init__.py` if its importable API changes.

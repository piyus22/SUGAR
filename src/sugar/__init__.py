"""SUGAR — a label-leakage audit of the Kaggle diabetes-prediction benchmark.

The headline result of this package is not a model score. It is that 64% of the
benchmark's labels are reproducible by a four-line rule over two columns, and
that the reported AUC of ~0.98 falls to ~0.80 once those columns are removed.
"""

__version__ = "2.0.0"

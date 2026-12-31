"""Paired statistics that respect the grouping of pairs by article."""
from collections import defaultdict

import numpy as np

from perspect import config


def article_bootstrap(columns, articles, statistic, n_boot=config.BOOTSTRAP_ITERATIONS):
    """Estimate and 95% CI of statistic(sums, n), resampling whole articles.

    `columns` holds one list of values per quantity. `statistic` receives their sums (one entry
    per quantity) and the number of pairs."""
    groups = defaultdict(list)
    for i, a in enumerate(articles):
        groups[a].append(i)
    values = np.asarray(columns, dtype=float)
    sums = np.array([values[:, g].sum(1) for g in groups.values()])
    sizes = np.array([len(g) for g in groups.values()], dtype=float)
    idx = np.random.default_rng(config.BOOTSTRAP_SEED).integers(0, len(sums), (n_boot, len(sums)))
    with np.errstate(divide="ignore", invalid="ignore"):
        boot = statistic(sums[idx].sum(1).T, sizes[idx].sum(1))
        estimate = statistic(sums.sum(0), sizes.sum())
    low, high = np.nanpercentile(boot, [2.5, 97.5])
    return float(estimate), float(low), float(high)


def paired_difference(a, b, articles):
    """Mean of a - b with its 95% CI."""
    return article_bootstrap([a, b], articles, lambda s, n: (s[0] - s[1]) / n)


def reader_specific_share(matched, mismatched, generic, articles):
    """(matched - mismatched) / (matched - generic) with its 95% CI."""
    return article_bootstrap([matched, mismatched, generic], articles,
                             lambda s, n: (s[0] - s[1]) / (s[0] - s[2]))

import matplotlib.pyplot as plt
import jax.numpy as jnp
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


def plot_one_d_predictions(X, y, X_pred, predictions):

    fig, ax = plt.subplots(figsize = (10, 7))

    ## plot actual data
    plt.scatter(X, y, s = 4, c = 'k', alpha = 0.5)

    ## plot regression line with CI
    lo, med, hi = jnp.percentile(predictions, jnp.array([2.5, 50, 97.5]), axis=0)
    plt.fill_between(X_pred, lo, hi, color='red', alpha = 0.2, label = "95% CI")
    plt.plot(X_pred, med, color = 'red', lw=1.5, label='median')
    plt.legend()
    plt.show()


CLUSTER_COLOURS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647', '#7a4a2b', '#35c4dc']
CLUSTER_MARKERS = ['o', 's', '^', 'D', 'v', 'P', 'X', '*', 'p', 'h']
OTHER_STYLE = ('#999999', '.')


def get_cluster_styles(labels, num_clusters):
    """
    (colour, marker) for each cluster index, handed out from the cluster with the most
    points to the fewest. If there are more clusters than colours, the rest share a grey one
    """
    counts = np.bincount(np.asarray(labels), minlength=num_clusters)
    styles = [OTHER_STYLE] * num_clusters
    for slot, k in enumerate(np.argsort(-counts, kind='stable')[:len(CLUSTER_COLOURS)]):
        styles[k] = (CLUSTER_COLOURS[slot], CLUSTER_MARKERS[slot])
    return styles


def plot_one_d_cluster_lines(X, y, X_pred, predictions, mu, eta, styles, max_draws=50):
    """
    Every cluster's regression line for a subset of posterior draws, with opacity
    proportional to the cluster's probability at that X

    mu, eta: (S, len(X_pred), K), with mu on the same scale as y
    """
    fig, ax = plt.subplots(figsize = (10, 7))
    X_pred, mu, eta = np.asarray(X_pred), np.asarray(mu), np.asarray(eta)

    ## evenly spaced posterior draws
    draws = np.unique(np.linspace(0, mu.shape[0] - 1, max_draws).astype(int))
    max_alpha = 0.35 # draws overlap, so keep even a certain cluster see-through

    has_other = False
    for k, (colour, marker) in enumerate(styles):
        points = np.stack([np.broadcast_to(X_pred, mu[draws, :, k].shape), mu[draws, :, k]], axis=-1)
        segments = np.stack([points[:, :-1], points[:, 1:]], axis=2).reshape(-1, 2, 2)
        prob = ((eta[draws, :-1, k] + eta[draws, 1:, k]) / 2).reshape(-1)
        keep = prob > 0.01 # too faint to see
        rgba = np.column_stack([np.tile(to_rgb(colour), (keep.sum(), 1)), max_alpha * prob[keep]])
        ax.add_collection(LineCollection(segments[keep], colors=rgba, linewidths=1), autolim=False)
        has_other |= (colour, marker) == OTHER_STYLE

    ax.scatter(X, y, s = 4, c = 'k', alpha = 0.5, zorder=3)

    ## bold median prediction, outlined in white to stand out from the lines
    med = np.median(np.asarray(predictions), axis=0)
    ax.plot(X_pred, med, color='white', lw=5.5, zorder=4)
    ax.plot(X_pred, med, color='k', lw=3, zorder=5)

    handles = [Line2D([], [], color='k', lw=3, label='median prediction')]
    handles += [
        Line2D([], [], color=style[0], lw=2, label=f'cluster {k}')
        for k, style in enumerate(styles) if style != OTHER_STYLE
    ]
    if has_other:
        handles.append(Line2D([], [], color=OTHER_STYLE[0], lw=2, label='other clusters'))
    ax.legend(handles=handles)
    ax.set_title(f'Cluster regression lines ({len(draws)} posterior draws, opacity = cluster probability)')
    plt.show()


def plot_one_d_clusters(X, y, X_pred, predictions, cluster_probs, eta, styles):
    """
    Predictions with each point coloured by its most probable cluster, with opacity
    equal to the probability of that cluster. The panel below stacks p(cluster | x), so a
    cluster's thickness is its probability and absent clusters have no thickness

    cluster_probs: (len(X), K)
    eta: (S, len(X_pred), K)
    """
    fig, (ax, ax_prob) = plt.subplots(
        2, 1, figsize=(10, 9), sharex=True, height_ratios=[3, 1], layout='constrained'
    )
    X, y, cluster_probs = np.asarray(X), np.asarray(y), np.asarray(cluster_probs)
    labels = cluster_probs.argmax(axis=-1)
    confidence = np.clip(cluster_probs.max(axis=-1), 0, 1) # guard against rounding above 1

    lo, med, hi = np.percentile(np.asarray(predictions), [2.5, 50, 97.5], axis=0)
    ax.fill_between(X_pred, lo, hi, color='k', alpha=0.1, lw=0, label='95% CI')
    ax.plot(X_pred, med, color='k', lw=1.5, label='median')

    for k in np.unique(labels):
        colour, marker = styles[k]
        mask = labels == k
        ax.scatter(
            X[mask], y[mask], s=40, color=colour, marker=marker, alpha=confidence[mask],
            linewidths=0, zorder=3
        )
        # empty scatter so the legend shows the solid colour
        ax.scatter([], [], s=40, color=colour, marker=marker, linewidths=0, label=f'cluster {k} (n={mask.sum()})')
    ax.legend()
    ax.set_title('Points coloured by most probable cluster (opacity = probability)')
    ax.set_ylabel('y')

    ## stack clusters left to right by where they sit in x, with the shared grey ones on top
    probs = np.asarray(eta).mean(axis=0)  # (len(X_pred), K)
    centres = (np.asarray(X_pred) @ probs) / np.maximum(probs.sum(axis=0), 1e-12)
    order = sorted(range(len(styles)), key=lambda k: (styles[k] == OTHER_STYLE, centres[k]))
    # no outlines or anti-aliasing, as the seams would make zero-probability clusters visible
    ax_prob.stackplot(X_pred, probs[:, order].T, colors=[styles[k][0] for k in order], linewidth=0, antialiased=False)
    ax_prob.set_ylim(0, 1)
    ax_prob.set_ylabel('p(cluster | x)')
    ax_prob.set_xlabel('x')
    ax_prob.set_title('Cluster probabilities', fontsize=10)
    handles = [
        Patch(color=style[0], label=f'cluster {k}')
        for k, style in enumerate(styles) if style != OTHER_STYLE
    ]
    if OTHER_STYLE in styles:
        handles.append(Patch(color=OTHER_STYLE[0], label='other clusters'))
    ax_prob.legend(handles=handles, loc='center left', bbox_to_anchor=(1, 0.5), fontsize=8, frameon=False)
    plt.show()

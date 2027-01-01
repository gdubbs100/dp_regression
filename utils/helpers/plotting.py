import matplotlib.pyplot as plt
import jax.numpy as jnp
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


def finish_plot(fig, save_path=None):
    """
    Save and close the figure if save_path is given, otherwise show it
    """
    if save_path is None:
        plt.show()
    else:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)


def plot_one_d_predictions(X, y, X_pred, predictions, title=None, save_path=None):

    fig, ax = plt.subplots(figsize = (10, 7))

    ## plot actual data
    plt.scatter(X, y, s = 4, c = 'k', alpha = 0.5)

    ## plot regression line with CI
    lo, med, hi = jnp.percentile(predictions, jnp.array([2.5, 50, 97.5]), axis=0)
    plt.fill_between(X_pred, lo, hi, color='red', alpha = 0.2, label = "95% CI")
    plt.plot(X_pred, med, color = 'red', lw=1.5, label='median')
    plt.legend()
    if title is not None:
        ax.set_title(title)
    finish_plot(fig, save_path)


CLUSTER_COLOURS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647', '#7a4a2b', '#35c4dc']
OTHER_COLOUR = '#999999'
TRAIN_MARKER, TEST_MARKER = 'o', '^'


def get_cluster_colours(labels, num_clusters):
    """
    Colour for each cluster index, handed out from the cluster with the most
    points to the fewest. If there are more clusters than colours, the rest share a grey one
    """
    counts = np.bincount(np.asarray(labels), minlength=num_clusters)
    colours = [OTHER_COLOUR] * num_clusters
    for slot, k in enumerate(np.argsort(-counts, kind='stable')[:len(CLUSTER_COLOURS)]):
        colours[k] = CLUSTER_COLOURS[slot]
    return colours


def plot_one_d_cluster_lines(X, y, X_pred, predictions, mu, eta, colours, max_draws=50, title=None, save_path=None):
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
    for k, colour in enumerate(colours):
        points = np.stack([np.broadcast_to(X_pred, mu[draws, :, k].shape), mu[draws, :, k]], axis=-1)
        segments = np.stack([points[:, :-1], points[:, 1:]], axis=2).reshape(-1, 2, 2)
        prob = ((eta[draws, :-1, k] + eta[draws, 1:, k]) / 2).reshape(-1)
        keep = prob > 0.01 # too faint to see
        rgba = np.column_stack([np.tile(to_rgb(colour), (keep.sum(), 1)), max_alpha * prob[keep]])
        ax.add_collection(LineCollection(segments[keep], colors=rgba, linewidths=1), autolim=False)
        has_other |= colour == OTHER_COLOUR

    ax.scatter(X, y, s = 4, c = 'k', alpha = 0.5, zorder=3)

    ## bold median prediction, outlined in white to stand out from the lines
    med = np.median(np.asarray(predictions), axis=0)
    ax.plot(X_pred, med, color='white', lw=5.5, zorder=4)
    ax.plot(X_pred, med, color='k', lw=3, zorder=5)

    handles = [Line2D([], [], color='k', lw=3, label='median prediction')]
    handles += [
        Line2D([], [], color=colour, lw=2, label=f'cluster {k}')
        for k, colour in enumerate(colours) if colour != OTHER_COLOUR
    ]
    if has_other:
        handles.append(Line2D([], [], color=OTHER_COLOUR, lw=2, label='other clusters'))
    ax.legend(handles=handles)
    subtitle = f'Cluster regression lines ({len(draws)} posterior draws, opacity = cluster probability)'
    ax.set_title(subtitle if title is None else f'{title}\n{subtitle}')
    finish_plot(fig, save_path)


def plot_one_d_clusters(X, y, X_pred, predictions, cluster_probs, eta, colours, is_test, title=None, save_path=None):
    """
    Predictions with each point coloured by its most probable cluster, with opacity
    equal to the probability of that cluster, and shape showing train or test. The panel below stacks p(cluster | x), so a
    cluster's thickness is its probability and absent clusters have no thickness

    cluster_probs: (len(X), K)
    eta: (S, len(X_pred), K)
    is_test: (len(X),) boolean, True for test points
    """
    fig, (ax, ax_prob) = plt.subplots(
        2, 1, figsize=(10, 9), sharex=True, height_ratios=[3, 1], layout='constrained'
    )
    X, y, cluster_probs = np.asarray(X), np.asarray(y), np.asarray(cluster_probs)
    is_test = np.asarray(is_test, dtype=bool)
    labels = cluster_probs.argmax(axis=-1)
    confidence = np.clip(cluster_probs.max(axis=-1), 0, 1) # guard against rounding above 1

    lo, med, hi = np.percentile(np.asarray(predictions), [2.5, 50, 97.5], axis=0)
    ax.fill_between(X_pred, lo, hi, color='k', alpha=0.1, lw=0, label='95% CI')
    ax.plot(X_pred, med, color='k', lw=1.5, label='median')

    splits = [('train', TRAIN_MARKER, ~is_test), ('test', TEST_MARKER, is_test)]
    for _, marker, in_split in splits:
        for k in np.unique(labels[in_split]):
            mask = in_split & (labels == k)
            ax.scatter(
                X[mask], y[mask], s=40, color=colours[k], marker=marker, alpha=confidence[mask],
                linewidths=0, zorder=3
            )

    ## legend shows colour (cluster) and shape (train / test) separately
    handles, _ = ax.get_legend_handles_labels()
    handles += [
        Line2D([], [], color='#555555', marker=marker, ls='', label=f'{name} (n={in_split.sum()})')
        for name, marker, in_split in splits
    ]
    handles += [
        Patch(color=colours[k], label=f'cluster {k} (n={(labels == k).sum()})')
        for k in np.unique(labels)
    ]
    ax.legend(handles=handles)
    subtitle = 'Points coloured by most probable cluster (opacity = probability)'
    ax.set_title(subtitle if title is None else f'{title}\n{subtitle}')
    ax.set_ylabel('y')

    ## stack clusters left to right by where they sit in x, with the shared grey ones on top
    probs = np.asarray(eta).mean(axis=0)  # (len(X_pred), K)
    centres = (np.asarray(X_pred) @ probs) / np.maximum(probs.sum(axis=0), 1e-12)
    order = sorted(range(len(colours)), key=lambda k: (colours[k] == OTHER_COLOUR, centres[k]))
    # no outlines or anti-aliasing, as the seams would make zero-probability clusters visible
    ax_prob.stackplot(X_pred, probs[:, order].T, colors=[colours[k] for k in order], linewidth=0, antialiased=False)
    ax_prob.set_ylim(0, 1)
    ax_prob.set_ylabel('p(cluster | x)')
    ax_prob.set_xlabel('x')
    ax_prob.set_title('Cluster probabilities', fontsize=10)
    handles = [
        Patch(color=colour, label=f'cluster {k}')
        for k, colour in enumerate(colours) if colour != OTHER_COLOUR
    ]
    if OTHER_COLOUR in colours:
        handles.append(Patch(color=OTHER_COLOUR, label='other clusters'))
    ax_prob.legend(handles=handles, loc='center left', bbox_to_anchor=(1, 0.5), fontsize=8, frameon=False)
    finish_plot(fig, save_path)

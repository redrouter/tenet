"""A layer-local mean-difference projection at attention and MLP write sites.

Unlike diff_means, this uses each destination layer's residual class-mean
axis instead of broadcasting one source layer's axis. This is an experimental
control for separating layer/direction choice from clamp token policy.
Implemented from the projection equation in Arditi et al., arXiv:2406.11717.
"""

from tenet.extract.directions import difference_in_means
from tenet.extract.pipeline import Built, Method, ablation


def build(acts, req):
    layers = list(req.layers or range(acts.n_layers))
    basis = difference_in_means(acts.statistics()).vectors[layers, :1].contiguous()
    return Built(ablation('layerwise', basis, layers, acts.n_layers), layers,
                 {'scope': 'layer_local', 'application': 'attention and MLP writers',
                  'embeddings': layers == list(range(acts.n_layers)),
                  'behavioral_validation': 'experimental; late-window search found no confirmed gain'})


METHOD = Method('layerwise_diff_means', 'ablate', 'Arditi et al. 2024, arXiv:2406.11717',
                {}, {}, build, intents=('suppress',))
COMPONENT = METHOD.component

# cuTAGI

Tractable Approximate Gaussian Inference (TAGI) library: Bayesian neural
networks trained by closed-form Gaussian updates instead of gradients. This
glossary covers the language used in the transformer training work.

## Language

**Readout**:
A final layer whose output an observation model observes. A net may have
several, such as a policy readout and a value readout; in the language model it
maps the hidden width to the vocabulary width.
_Avoid_: output layer, head, classifier

**Path units**:
The output units a token's label selects in the hierarchical softmax, one per
tree level. Only these units are observed for that token.
_Avoid_: target nodes, selected indices, observed units

**Touched rows**:
The weight rows that receive a non-zero delta in one training step. For the
readout, the union of all tokens' path units in the batch; for the embedding,
the distinct non-padding tokens in the batch. The step updates only those rows;
the embedding backward writes only those delta rows and leaves the rest stale.

**Dense path**:
Training in which the readout computes, ships and updates every vocabulary
unit, whether observed or not.

**Sparse readout**:
Training in which the readout computes, ships and updates only the path units,
yielding the same posterior as the dense path.

**Kernel parity**:
Evaluation level one: a new kernel or layer reproduces the old one's outputs on
the same inputs, to a stated tolerance.
_Avoid_: unit check, check 1

**Cross-entropy check**:
Evaluation level two: a training run with the new code reaches the same
validation cross-entropy as the previous runs at the same depth.
_Avoid_: training check, check 3

**Metric iteration**:
A training step on which sampled metrics are computed. It runs the dense path
so the full vocabulary distribution is available.

## Layer rebuild

**Moments**:
The mean and variance of one tensor in the forward pass, always carried as a
pair.
_Avoid_: Gaussian, hidden states, states

**Moments delta**:
The mean and variance corrections of one tensor in the backward pass.
_Avoid_: Deltas, delta states

**Observation model**:
The rule that turns an observation of an output tensor into that output's
moments delta.
_Avoid_: output updater

**Innovation**:
The gap between an observation and the predicted mean of the readout output.
_Avoid_: residual, error

**Output delta**:
The moments delta an observation model writes at a readout: the innovation
divided by the predicted variance plus the observation noise variance.
_Avoid_: innovation, output update

**Primitive**:
An operation whose moments compose exactly from its inputs' moments: add,
multiply by a constant, layout views, and the Gaussian product with a known
covariance.

**Native layer**:
A layer whose moments are derived by hand because they do not compose from
primitives.

**Frozen layer**:
A layer whose weights are point estimates with no variance and receive no
update.

**Legacy**:
The layer code in place before the rebuild. It stays untouched until cutover.

**Cutover**:
The switch after which the rebuilt layers serve the existing user imports and
the legacy versions of those layers are deleted.

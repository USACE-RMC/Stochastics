"""Bind fixed Stochastics assignments to a concrete recipe input configuration.

A recipe generator called with ``sampling_plan`` (``stochastics.recipe.rainfall.generate_rainfall_frequency``,
``stochastics.recipe.sst.generate_sst_fixed_quota``) hands it here with the generator's own seed, allocation, binding and
streams. Settings build a new plan (``stochastics.sampling.plan.build_sampling_plan``); a plan, or its document, is
replayed only when it matches those inputs exactly. The guide "Fixed sampling plans" shows the use.
"""
from __future__ import annotations

import json

from stochastics.sampling.plan import SamplingPlan, build_sampling_plan

__all__ = ["bind_plan"]


def bind_plan(request, *, master_seed, realizations, counts, masses, binding,
              ku_streams, ku_seed_streams, nv_streams, seed_streams):
    """Build from explicit settings or validate an existing immutable plan for replay.

    Parameters
    ----------
    request : dict or SamplingPlan
        The ``design_id``, ``revision``, ``ku_method`` and ``nv_method`` settings of a new plan, or a plan (or its
        document, a dict carrying ``contract``) to replay.
    master_seed : int
        The generator's master seed.
    realizations : int
        The knowledge-uncertainty realizations.
    counts : list of int
        The natural-variability events of each stratum.
    masses : list of float
        Each stratum's probability mass.
    binding : dict
        The consuming design and its conventions, recorded in the plan.
    ku_streams, ku_seed_streams, nv_streams, seed_streams : sequence of str
        The named uniform and seed streams of the knowledge-uncertainty and natural-variability loops.

    Returns
    -------
    SamplingPlan
        The plan, built or validated for these inputs.

    Raises
    ------
    ValueError
        If ``request`` is neither settings nor a plan, or the plan does not match the inputs, streams, seed or
        allocation.
    """
    if isinstance(request, dict) and "contract" in request:
        request = SamplingPlan.from_document(request)
    if isinstance(request, SamplingPlan):
        plan = request
    else:
        if not isinstance(request, dict) or set(request) != {"design_id", "revision", "ku_method", "nv_method"}:
            raise ValueError("sampling_plan requires a plan or design_id/revision/ku_method/nv_method settings.")
        plan = build_sampling_plan(**request, master_seed=master_seed, ku_count=realizations,
            nv_counts=counts, stratum_masses=masses, binding=binding, ku_streams=ku_streams,
            ku_seed_streams=ku_seed_streams, nv_streams=nv_streams, seed_streams=seed_streams)
    doc = plan.to_document()
    checks = (doc["master_seed"] == master_seed, doc["ku"]["count"] == realizations,
              doc["nv"]["counts"] == counts, doc["nv"]["stratum_masses"] == masses,
              doc["binding"] == json.loads(json.dumps(binding)),
              set(doc["ku"]["uniforms"]) == set(ku_streams), set(doc["ku"]["seeds"]) == set(ku_seed_streams),
              set(doc["nv"]["uniforms"]) == set(nv_streams), set(doc["nv"]["seeds"]) == set(seed_streams),
              doc["ku"]["method"] in ("MonteCarlo", "LatinHypercube"))
    if not all(checks):
        raise ValueError("sampling plan does not match this recipe's inputs, streams, seed or allocation.")
    return plan

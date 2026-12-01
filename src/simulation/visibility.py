"""Shared visibility contract for every LiteArm capture path.

The wrist reference mesh (the orange ``ee_vis``) and the ``tcp`` site stay in
the model because FK, IK, and the grasp checks use them. RGB captures must hide
both. The group numbers and names live here so collectors, dataset rebuilds,
paired renders, and scene previews cannot drift apart.

This module deliberately has no module-level MuJoCo import. It can be imported
by tools that only need the constants, while the helpers import MuJoCo when
they are called.
"""
from __future__ import annotations

COLLISION_GROUP = 3
REFERENCE_GROUP = 4
OPERATOR_GROUP = 5
REFERENCE_GEOM = "ee_vis"
REFERENCE_SITE = "tcp"
REFERENCE_PRIMS = (REFERENCE_GEOM, REFERENCE_SITE)


def set_reference_groups_spec(spec) -> None:
    """Move the reference mesh and TCP site into ``REFERENCE_GROUP``.

    ``spec`` is a ``mujoco.MjSpec``. Missing names are ignored so the helper
    also works for reduced test models.
    """
    geom = spec.geom(REFERENCE_GEOM)
    if geom is not None:
        geom.group = REFERENCE_GROUP
    site = spec.site(REFERENCE_SITE)
    if site is not None:
        site.group = REFERENCE_GROUP


def set_reference_groups(model) -> None:
    """Move the reference mesh and TCP site into ``REFERENCE_GROUP``.

    ``model`` is a compiled ``mujoco.MjModel``. This is the entry point for
    scenes that load a combined MJCF instead of building an ``MjSpec``, such as
    the bus-table preview. Missing names are ignored.
    """
    import mujoco

    for object_type, name, attribute in (
        (mujoco.mjtObj.mjOBJ_GEOM, REFERENCE_GEOM, "geom_group"),
        (mujoco.mjtObj.mjOBJ_SITE, REFERENCE_SITE, "site_group"),
    ):
        index = mujoco.mj_name2id(model, object_type, name)
        if index >= 0:
            getattr(model, attribute)[index] = REFERENCE_GROUP


def capture_option(operator: bool = False):
    """Return a scene option that hides collision and reference geometry.

    ``operator=True`` shows the simulated operator group. Callers that animate
    the operator still own that geometry; this helper only fixes the groups
    that every capture must hide.
    """
    import mujoco

    option = mujoco.MjvOption()
    option.geomgroup[COLLISION_GROUP] = 0
    option.geomgroup[REFERENCE_GROUP] = 0
    option.sitegroup[REFERENCE_GROUP] = 0
    option.geomgroup[OPERATOR_GROUP] = int(operator)
    return option

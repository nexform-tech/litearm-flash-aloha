import pytest

mujoco = pytest.importorskip("mujoco")

from occlusion_masking.simulation.visibility import (
    COLLISION_GROUP,
    OPERATOR_GROUP,
    REFERENCE_GEOM,
    REFERENCE_GROUP,
    REFERENCE_PRIMS,
    REFERENCE_SITE,
    capture_option,
    set_reference_groups,
    set_reference_groups_spec,
)

SCENE = """
<mujoco>
  <worldbody>
    <body name="robot">
      <geom name="ee_vis" type="box" size="0.01 0.01 0.01" />
      <site name="tcp" size="0.01" />
      <geom name="collision" type="box" size="0.01 0.01 0.01" group="3" />
      <geom name="operator" type="box" size="0.01 0.01 0.01" group="5" />
    </body>
  </worldbody>
</mujoco>
"""


def test_visibility_group_contract_is_stable():
    assert (COLLISION_GROUP, REFERENCE_GROUP, OPERATOR_GROUP) == (3, 4, 5)
    assert REFERENCE_PRIMS == (REFERENCE_GEOM, REFERENCE_SITE) == ("ee_vis", "tcp")


def test_spec_helper_moves_reference_geometry_before_compile():
    spec = mujoco.MjSpec.from_string(SCENE)
    set_reference_groups_spec(spec)
    model = spec.compile()
    geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, REFERENCE_GEOM)
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, REFERENCE_SITE)
    assert model.geom_group[geom] == REFERENCE_GROUP
    assert model.site_group[site] == REFERENCE_GROUP


def test_model_helper_moves_reference_geometry_after_compile():
    model = mujoco.MjModel.from_xml_string(SCENE)
    geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, REFERENCE_GEOM)
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, REFERENCE_SITE)
    assert model.geom_group[geom] == 0
    assert model.site_group[site] == 0
    set_reference_groups(model)
    assert model.geom_group[geom] == REFERENCE_GROUP
    assert model.site_group[site] == REFERENCE_GROUP
    set_reference_groups(model)
    assert model.geom_group[geom] == REFERENCE_GROUP


def test_helpers_ignore_models_without_reference_names():
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><geom name="other" size="0.1 0.1 0.1" /></worldbody></mujoco>'
    )
    set_reference_groups(model)
    spec = mujoco.MjSpec.from_string(
        '<mujoco><worldbody><geom name="other" size="0.1 0.1 0.1" /></worldbody></mujoco>'
    )
    set_reference_groups_spec(spec)
    spec.compile()


def test_capture_option_hides_collision_and_reference_groups():
    hidden = capture_option(operator=False)
    assert hidden.geomgroup[COLLISION_GROUP] == 0
    assert hidden.geomgroup[REFERENCE_GROUP] == 0
    assert hidden.sitegroup[REFERENCE_GROUP] == 0
    assert hidden.geomgroup[OPERATOR_GROUP] == 0
    assert hidden.geomgroup[0] == 1

    visible = capture_option(operator=True)
    assert visible.geomgroup[COLLISION_GROUP] == 0
    assert visible.geomgroup[REFERENCE_GROUP] == 0
    assert visible.sitegroup[REFERENCE_GROUP] == 0
    assert visible.geomgroup[OPERATOR_GROUP] == 1

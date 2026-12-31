"""Regression tests for vendored prxteinmpnn PSA subset."""

import jax.numpy as jnp
import pytest

from old_psa.psa import (
  calculate_deformation_gradient,
  calculate_green_lagrange_strain,
  calculate_principal_strains,
  run_psa,
)
from old_psa.spatial import cartesian_to_cylindrical
from old_psa.structures import Protein
from old_psa.weights import linear_weights
from checks import assert_close


@pytest.fixture
def reference_coordinates() -> jnp.ndarray:
  return jnp.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])


@pytest.fixture
def deformed_coordinates() -> jnp.ndarray:
  return jnp.array([[1.1, 0.1, 0.0], [0.1, 1.1, 0.0], [0.0, 0.0, 1.0]])


def test_calculate_deformation_gradient(reference_coordinates, deformed_coordinates) -> None:
  deformation_gradient = calculate_deformation_gradient(reference_coordinates, deformed_coordinates)
  assert deformation_gradient.shape == (3, 3)


def test_calculate_green_lagrange_strain(reference_coordinates, deformed_coordinates) -> None:
  deformation_gradient = calculate_deformation_gradient(reference_coordinates, deformed_coordinates)
  green_lagrange_strain = calculate_green_lagrange_strain(deformation_gradient)
  assert green_lagrange_strain.shape == (3, 3)


def test_calculate_principal_strains(reference_coordinates, deformed_coordinates) -> None:
  deformation_gradient = calculate_deformation_gradient(reference_coordinates, deformed_coordinates)
  green_lagrange_strain = calculate_green_lagrange_strain(deformation_gradient)
  principal_strains = calculate_principal_strains(green_lagrange_strain)
  assert principal_strains.shape == (3,)


def test_run_psa(synthetic_protein) -> None:
  ref_coords = synthetic_protein.coordinates
  deformed_coords = ref_coords * 1.1

  ref_protein = synthetic_protein
  deformed_protein = Protein(
    coordinates=deformed_coords,
    aatype=synthetic_protein.aatype,
    one_hot_sequence=synthetic_protein.one_hot_sequence,
    mask=synthetic_protein.mask,
    residue_index=synthetic_protein.residue_index,
    chain_index=synthetic_protein.chain_index,
  )
  results = run_psa(ref_protein, deformed_protein)
  assert "deformation_gradient" in results
  assert "green_lagrange_strain" in results
  assert "principal_strains" in results
  assert_close(results["deformation_gradient"], jnp.eye(3) * 1.1, rtol=1e-5, atol=1e-5)


def test_linear_weights() -> None:
  coordinates = jnp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
  r_inner = 1.0
  r_outer = 2.0
  weights = linear_weights(coordinates, r_inner, r_outer)
  expected_weights = jnp.array(
    [
      [1.0, 1.0, 0.0],
      [1.0, 1.0, 0.0],
      [0.0, 0.0, 1.0],
    ],
  )
  assert_close(weights, expected_weights, rtol=1e-5, atol=1e-8)


def test_cartesian_to_cylindrical() -> None:
  cartesian_coords = jnp.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
  cylindrical_coords = cartesian_to_cylindrical(cartesian_coords)
  expected_coords = jnp.array(
    [[1.0, 0.0, 0.0], [1.0, jnp.pi / 2, 0.0], [jnp.sqrt(2.0), jnp.pi / 4, 1.0]],
  )
  assert_close(cylindrical_coords, expected_coords, rtol=1e-5, atol=1e-8)

// Copyright (c) 2017-2026, Lawrence Livermore National Security, LLC and other CEED contributors.
// All Rights Reserved. See the top-level LICENSE and NOTICE files for details.
//
// SPDX-License-Identifier: BSD-2-Clause
//
// This file is part of CEED:  http://github.com/ceed

#include <petscdmplex.h>
#include <petscfe.h>

#include "../examples/solids/include/setup-dm.h"

// solids uses PetscFE for the field layout and libCEED for integration.
int main(int argc, char **argv) {
  struct AppCtx_ app        = {.forcing_choice = FORCE_MMS, .test_mode = PETSC_TRUE};
  const PetscInt faces[]    = {1, 1, 1};
  const PetscInt degrees[]  = {7, 4, 2};
  const PetscInt num_comp[] = {3, 1, 8};  // Displacement, energy, diagnostic
  DM             mesh;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, NULL));
  PetscCall(DMPlexCreateBoxMesh(PETSC_COMM_WORLD, 3, PETSC_FALSE, faces, NULL, NULL, NULL, PETSC_TRUE, 0, PETSC_FALSE, &mesh));
  for (size_t i = 0; i < sizeof(degrees) / sizeof(degrees[0]); i++) {
    DM              dm;
    PetscObject     field;
    PetscQuadrature quadrature;
    PetscInt        points, dimension;
    const PetscInt  degree = degrees[i], components = num_comp[i];

    PetscCall(DMClone(mesh, &dm));
    PetscCall(SetupDMByDegree(dm, &app, degree, i == 0 ? PETSC_TRUE : PETSC_FALSE, components));
    PetscCall(DMGetField(dm, 0, NULL, &field));
    PetscCall(PetscFEGetDimension((PetscFE)field, &dimension));
    PetscCheck(dimension == components * PetscPowInt(degree + 1, 3), PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Unexpected FE dimension %" PetscInt_FMT,
               dimension);
    PetscCall(PetscFEGetQuadrature((PetscFE)field, &quadrature));
    PetscCall(PetscQuadratureGetData(quadrature, NULL, NULL, &points, NULL, NULL));
    PetscCheck(points == 1, PETSC_COMM_WORLD, PETSC_ERR_PLIB,
               "Degree %" PetscInt_FMT " solid field has %" PetscInt_FMT " unused host quadrature points", degree, points);
    PetscCall(DMDestroy(&dm));
  }
  PetscCall(DMDestroy(&mesh));
  PetscCall(PetscFinalize());
  return 0;
}

// Copyright (c) 2017-2026, Lawrence Livermore National Security, LLC and other CEED contributors.
// All Rights Reserved. See the top-level LICENSE and NOTICE files for details.
//
// SPDX-License-Identifier: BSD-2-Clause
//
// This file is part of CEED:  http://github.com/ceed

#include <petscdmplex.h>

#include "../examples/petsc/include/bpsproblemdata.h"
#include "../examples/petsc/include/libceedsetup.h"
#include "../examples/petsc/include/matops.h"
#include "../examples/petsc/include/petscutils.h"

// The only free Q1 basis function on the 2x2x2 box is the product of three
// center hats. Its Q2 nodal sum is 2^3 and its energy is 3 * 4 * (1/3)^2.
int main(int argc, char **argv) {
  const PetscInt               cells[] = {2, 2, 2};
  const PetscReal              tol     = 1000 * PETSC_MACHINE_EPSILON;
  MPI_Comm                     comm;
  Ceed                         ceed;
  DM                           mesh, dm[2];
  Vec                          x[2], local[2], y[2];
  PetscInt                     n[2], N[2];
  CeedData                     data[2];
  struct OperatorApplyContext_ apply[2];
  struct ProlongRestrContext_  transfer;
  Mat                          P;
  PetscScalar                  sum, energy;
  PetscReal                    norm;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, NULL));
  comm = PETSC_COMM_WORLD;
  PetscCall(CeedInit("/cpu/self/ref/serial", &ceed));
  PetscCall(DMPlexCreateBoxMesh(comm, 3, PETSC_FALSE, cells, NULL, NULL, NULL, PETSC_TRUE, 0, PETSC_FALSE, &mesh));
  PetscCall(DMSetFromOptions(mesh));
  for (PetscInt i = 0; i < 2; i++) {
    PetscInt size;

    PetscCall(DMClone(mesh, &dm[i]));
    PetscCall(SetupDMByDegree(dm[i], i + 1, 2 - i, 1, 3, PETSC_TRUE));
    PetscCall(DMCreateGlobalVector(dm[i], &x[i]));
    PetscCall(VecDuplicate(x[i], &y[i]));
    PetscCall(DMCreateLocalVector(dm[i], &local[i]));
    PetscCall(VecGetLocalSize(x[i], &n[i]));
    PetscCall(VecGetSize(x[i], &N[i]));
    PetscCall(VecGetSize(local[i], &size));
    PetscCall(PetscNew(&data[i]));
    PetscCall(SetupLibceedByDegree(dm[i], ceed, i + 1, 3, 2 - i, 3, 1, N[i], size, bp_options[CEED_BP3], data[i], PETSC_FALSE,
                                   i ? PETSC_TRUE : PETSC_FALSE, NULL, NULL));
  }
  PetscCheck(N[0] == 1 && N[1] == 27, comm, PETSC_ERR_PLIB, "Expected Q1 and Q2 free spaces");
  PetscCall(CeedLevelTransferSetup(dm[1], data[0], data[1], x[1], local[1]));
  for (PetscInt i = 1; i >= 0; i--) {
    PetscCall(VecZeroEntries(local[i]));
    PetscCall(SetupApplyOperatorCtx(comm, dm[i], ceed, data[i], local[i], &apply[i]));
  }
  PetscCall(SetupProlongRestrCtx(&apply[0], &apply[1], data[1], &transfer));
  PetscCall(MatCreateShell(comm, n[1], n[0], N[1], N[0], &transfer, &P));
  PetscCall(MatShellSetOperation(P, MATOP_MULT, (void (*)(void))MatMult_Prolong));
  PetscCall(MatShellSetOperation(P, MATOP_MULT_TRANSPOSE, (void (*)(void))MatMult_Restrict));

  PetscCall(VecSet(x[0], 1.0));
  PetscCall(MatMult(P, x[0], x[1]));
  PetscCall(VecNorm(x[1], NORM_INFINITY, &norm));
  PetscCall(VecSum(x[1], &sum));
  PetscCheck(PetscAbsReal(norm - 1) < tol && PetscAbsScalar(sum - 8) < tol, comm, PETSC_ERR_PLIB, "Incorrect prolongation of center hat");
  PetscCall(ApplyLocal_Ceed(x[1], y[1], &apply[1]));
  PetscCall(VecDot(x[1], y[1], &energy));
  PetscCheck(PetscAbsScalar(energy - 4.0 / 3) < tol, comm, PETSC_ERR_PLIB, "Incorrect fine energy");
  PetscCall(MatMultTranspose(P, y[1], y[0]));
  PetscCall(VecSum(y[0], &sum));
  PetscCheck(PetscAbsScalar(sum - energy) < tol, comm, PETSC_ERR_PLIB, "Restriction is not the transpose of prolongation");
  PetscCall(ApplyLocal_Ceed(x[0], y[0], &apply[0]));
  PetscCall(VecSum(y[0], &sum));
  PetscCheck(PetscAbsScalar(sum - energy) < tol, comm, PETSC_ERR_PLIB, "Coarse action after restriction differs from Galerkin action");

  // Do not insert a prolongation before the coarse apply. It could hide stale
  // constrained values left by the restriction in a shared local vector.
  PetscCall(VecSet(x[1], 1.0));
  PetscCall(MatMultTranspose(P, x[1], y[0]));
  PetscCall(VecSum(y[0], &sum));
  PetscCheck(PetscAbsScalar(sum - 8) < tol, comm, PETSC_ERR_PLIB, "Incorrect restriction of ones");
  PetscCall(VecZeroEntries(x[0]));
  PetscCall(ApplyLocal_Ceed(x[0], y[0], &apply[0]));
  PetscCall(VecNorm(y[0], NORM_INFINITY, &norm));
  PetscCheck(norm == 0, comm, PETSC_ERR_PLIB, "Restriction contaminated the coarse Dirichlet boundary");

  PetscCall(MatDestroy(&P));
  for (PetscInt i = 0; i < 2; i++) {
    PetscCall(VecDestroy(&x[i]));
    PetscCall(VecDestroy(&y[i]));
    PetscCall(VecDestroy(&local[i]));
    PetscCall(VecDestroy(&apply[i].Y_loc));
    PetscCall(CeedDataDestroy(i, data[i]));
    PetscCall(DMDestroy(&dm[i]));
  }
  PetscCall(DMDestroy(&mesh));
  PetscCall(CeedDestroy(&ceed));
  PetscCall(PetscFinalize());
  return 0;
}

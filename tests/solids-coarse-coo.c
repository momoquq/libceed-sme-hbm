// Copyright (c) 2017-2026, Lawrence Livermore National Security, LLC and other CEED contributors.
// All Rights Reserved. See the top-level LICENSE and NOTICE files for details.
//
// SPDX-License-Identifier: BSD-2-Clause
//
// This file is part of CEED:  http://github.com/ceed

#include "../examples/solids/include/misc.h"

int main(int argc, char **argv) {
  Ceed                 ceed;
  CeedElemRestriction  restriction;
  CeedBasis            basis;
  CeedQFunction        identity;
  const CeedScalar     one = 1, zero = 0;
  const CeedInt        offsets[] = {0, 0};
  PetscInt             rows[] = {0, 0}, cols[] = {0, 0};
  Mat                  shell;
  struct FormJacobCtx_ ctx = {.num_levels = 1, .jacob_mat = &shell};

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, NULL));
  // Two elements share one degree of freedom. Each contributes one on every assembly.
  CeedInit("/cpu/self/ref/serial", &ceed);
  CeedElemRestrictionCreate(ceed, 2, 1, 1, 1, 1, CEED_MEM_HOST, CEED_COPY_VALUES, offsets, &restriction);
  CeedBasisCreateTensorH1(ceed, 1, 1, 1, 1, &one, &zero, &zero, &one, &basis);
  CeedQFunctionCreateIdentity(ceed, 1, CEED_EVAL_INTERP, CEED_EVAL_INTERP, &identity);
  CeedOperatorCreate(ceed, identity, CEED_QFUNCTION_NONE, CEED_QFUNCTION_NONE, &ctx.op_coarse);
  CeedOperatorSetField(ctx.op_coarse, "input", restriction, basis, CEED_VECTOR_ACTIVE);
  CeedOperatorSetField(ctx.op_coarse, "output", restriction, basis, CEED_VECTOR_ACTIVE);
  CeedVectorCreate(ceed, 2, &ctx.coo_values);
  PetscCall(MatCreateShell(PETSC_COMM_SELF, 1, 1, 1, 1, NULL, &shell));
  PetscCall(MatCreate(PETSC_COMM_SELF, &ctx.jacob_mat_coarse));
  PetscCall(MatSetSizes(ctx.jacob_mat_coarse, 1, 1, 1, 1));
  PetscCall(MatSetType(ctx.jacob_mat_coarse, MATSEQAIJ));
  PetscCall(MatSetPreallocationCOO(ctx.jacob_mat_coarse, 2, rows, cols));
  for (int i = 1; i <= 2; i++) {
    PetscScalar value;

    PetscCall(FormJacobian(NULL, NULL, shell, shell, &ctx));
    PetscCall(MatGetValue(ctx.jacob_mat_coarse, 0, 0, &value));
    PetscCheck(value == 2, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Coarse entry after assembly %d is %g, expected 2", i, (double)PetscRealPart(value));
  }
  PetscCall(MatDestroy(&ctx.jacob_mat_coarse));
  PetscCall(MatDestroy(&shell));
  CeedVectorDestroy(&ctx.coo_values);
  CeedOperatorDestroy(&ctx.op_coarse);
  CeedQFunctionDestroy(&identity);
  CeedBasisDestroy(&basis);
  CeedElemRestrictionDestroy(&restriction);
  CeedDestroy(&ceed);
  PetscCall(PetscFinalize());
  return 0;
}

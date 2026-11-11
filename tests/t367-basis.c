/// @file
/// Test collocated basis ApplyAdd and the collocated-gradient even-odd split
/// \test Test collocated basis ApplyAdd and the collocated-gradient even-odd split

//TESTARGS(only="cpu") {ceed_resource}
#include <ceed.h>
#include <ceed/backend.h>
#include <math.h>
#include <stdio.h>

// Nonzero initial output, so an overwrite by ApplyAdd is visible
static CeedScalar InitialValue(CeedInt i) { return 0.25 * (i % 13) - 1.5; }

static CeedScalar InputValue(CeedInt i) { return cos(0.37 * i + 0.2); }

static void FillVector(CeedVector vec, CeedScalar (*value)(CeedInt)) {
  CeedSize    length;
  CeedScalar *array;

  CeedVectorGetLength(vec, &length);
  CeedVectorGetArrayWrite(vec, CEED_MEM_HOST, &array);
  for (CeedSize i = 0; i < length; i++) array[i] = value((CeedInt)i);
  CeedVectorRestoreArray(vec, &array);
}

static void GetLengths(CeedBasis basis, CeedInt num_elem, CeedEvalMode eval_mode, CeedInt *num_u, CeedInt *num_v) {
  CeedInt dim, num_comp, num_nodes, num_qpts;

  CeedBasisGetDimension(basis, &dim);
  CeedBasisGetNumComponents(basis, &num_comp);
  CeedBasisGetNumNodes(basis, &num_nodes);
  CeedBasisGetNumQuadraturePoints(basis, &num_qpts);
  // Transpose: quadrature values in, nodal values out
  *num_u = num_elem * num_comp * num_qpts * (eval_mode == CEED_EVAL_GRAD ? dim : 1);
  *num_v = num_elem * num_comp * num_nodes;
}

// ApplyAdd on top of a nonzero output must equal that output plus Apply
static void CheckApplyAdd(Ceed ceed, CeedBasis basis, CeedInt num_elem, CeedEvalMode eval_mode, const char *label) {
  CeedInt    num_u, num_v;
  CeedVector u, v_apply, v_add;

  GetLengths(basis, num_elem, eval_mode, &num_u, &num_v);
  CeedVectorCreate(ceed, num_u, &u);
  CeedVectorCreate(ceed, num_v, &v_apply);
  CeedVectorCreate(ceed, num_v, &v_add);
  FillVector(u, InputValue);
  FillVector(v_add, InitialValue);

  CeedBasisApply(basis, num_elem, CEED_TRANSPOSE, eval_mode, u, v_apply);
  CeedBasisApplyAdd(basis, num_elem, CEED_TRANSPOSE, eval_mode, u, v_add);
  {
    const CeedScalar *apply_array, *add_array;

    CeedVectorGetArrayRead(v_apply, CEED_MEM_HOST, &apply_array);
    CeedVectorGetArrayRead(v_add, CEED_MEM_HOST, &add_array);
    for (CeedInt i = 0; i < num_v; i++) {
      const CeedScalar expected = InitialValue(i) + apply_array[i];

      if (fabs(add_array[i] - expected) > 100 * CEED_EPSILON * (fabs(expected) + 1.0)) {
        printf("[%s, %s ApplyAdd] entry %" CeedInt_FMT ": %f != %f\n", label, eval_mode == CEED_EVAL_GRAD ? "grad" : "interp", i, add_array[i],
               expected);
        break;
      }
    }
    CeedVectorRestoreArrayRead(v_apply, &apply_array);
    CeedVectorRestoreArrayRead(v_add, &add_array);
  }

  CeedVectorDestroy(&u);
  CeedVectorDestroy(&v_apply);
  CeedVectorDestroy(&v_add);
}

// Reflection symmetry of a square matrix, with the relative tolerance the library uses
static CeedSymmetryType ReflectionSymmetry(CeedInt n, const CeedScalar *matrix) {
  const CeedScalar tolerance = 100 * CEED_EPSILON;

  for (CeedInt i = 0; i < n * n; i++) {
    const CeedScalar value = matrix[i], mirror_value = matrix[n * n - 1 - i], scale = fabs(value) + fabs(mirror_value);

    if (scale >= tolerance && fabs(mirror_value + value) / scale >= tolerance) return CEED_SYMMETRY_NONE;
  }
  return CEED_SYMMETRY_ANTISYMMETRIC;
}

// Gradient with and without the even-odd split must agree in both directions
static void CheckEvenOddGrad(Ceed ceed, CeedBasis basis, CeedInt num_elem, CeedTransposeMode t_mode, const char *label) {
  CeedInt    num_u, num_v;
  CeedVector u, v_split, v_no_split;

  GetLengths(basis, num_elem, CEED_EVAL_GRAD, &num_u, &num_v);
  if (t_mode == CEED_NOTRANSPOSE) {
    const CeedInt swap = num_u;

    num_u = num_v;
    num_v = swap;
  }
  CeedVectorCreate(ceed, num_u, &u);
  CeedVectorCreate(ceed, num_v, &v_split);
  CeedVectorCreate(ceed, num_v, &v_no_split);
  FillVector(u, InputValue);

  CeedSetContractUseEvenOdd(ceed, true);
  CeedBasisApply(basis, num_elem, t_mode, CEED_EVAL_GRAD, u, v_split);
  CeedSetContractUseEvenOdd(ceed, false);
  CeedBasisApply(basis, num_elem, t_mode, CEED_EVAL_GRAD, u, v_no_split);
  {
    const CeedScalar *split_array, *no_split_array;

    CeedVectorGetArrayRead(v_split, CEED_MEM_HOST, &split_array);
    CeedVectorGetArrayRead(v_no_split, CEED_MEM_HOST, &no_split_array);
    for (CeedInt i = 0; i < num_v; i++) {
      if (fabs(split_array[i] - no_split_array[i]) > 100 * CEED_EPSILON * (fabs(no_split_array[i]) + 1.0)) {
        printf("[%s, grad %s] entry %" CeedInt_FMT ": even-odd %f != %f\n", label, t_mode == CEED_TRANSPOSE ? "transpose" : "notranspose", i,
               split_array[i], no_split_array[i]);
        break;
      }
    }
    CeedVectorRestoreArrayRead(v_split, &split_array);
    CeedVectorRestoreArrayRead(v_no_split, &no_split_array);
  }

  CeedVectorDestroy(&u);
  CeedVectorDestroy(&v_split);
  CeedVectorDestroy(&v_no_split);
}

int main(int argc, char **argv) {
  Ceed          ceed;
  const CeedInt num_elem = 2;

  CeedInit(argv[1], &ceed);

  // Collocated bases: Gauss-Lobatto quadrature on the Gauss-Lobatto nodes, so interpolation is the identity
  for (CeedInt dim = 1; dim <= 3; dim++) {
    for (CeedInt num_comp = 1; num_comp <= 3; num_comp += 2) {
      for (CeedInt p = 3; p <= 5; p += 2) {
        CeedBasis basis;
        bool      is_collocated;
        char      label[64];

        snprintf(label, sizeof(label), "collocated dim %" CeedInt_FMT ", comp %" CeedInt_FMT ", p %" CeedInt_FMT, dim, num_comp, p);
        CeedBasisCreateTensorH1Lagrange(ceed, dim, num_comp, p, p, CEED_GAUSS_LOBATTO, &basis);
        CeedBasisIsCollocated(basis, &is_collocated);
        if (!is_collocated) printf("[%s] basis is not collocated\n", label);
        CheckApplyAdd(ceed, basis, num_elem, CEED_EVAL_INTERP, label);
        CheckApplyAdd(ceed, basis, num_elem, CEED_EVAL_GRAD, label);
        CeedBasisDestroy(&basis);
      }
    }
  }

  // 3D collocated-gradient path: more Gauss points than nodes, so the collocated gradient matrix is Q x Q
  {
    const CeedInt num_cases = 2, ps[2] = {3, 2}, qs[2] = {4, 3}, num_comp = 2;

    for (CeedInt c = 0; c < num_cases; c++) {
      const CeedInt     p = ps[c], q = qs[c];
      CeedBasis         basis;
      CeedSymmetryType  expected, reported, grad_symmetry;
      const CeedScalar *collo_grad_1d;
      char              label[64];

      snprintf(label, sizeof(label), "collocated gradient p %" CeedInt_FMT ", q %" CeedInt_FMT, p, q);
      CeedBasisCreateTensorH1Lagrange(ceed, 3, num_comp, p, q, CEED_GAUSS, &basis);

      // The symmetry getter must describe the Q x Q collocated gradient itself, not another cached matrix
      CeedBasisGetCollocatedGrad1D(basis, &collo_grad_1d);
      expected = ReflectionSymmetry(q, collo_grad_1d);
      CeedBasisGetSymmetryTypeCollocatedGrad1D(basis, &reported);
      if (reported != expected)
        printf("[%s] collocated gradient symmetry %s != %s\n", label, CeedSymmetryTypes[reported], CeedSymmetryTypes[expected]);

      // Populate the ordinary gradient cache as well, so a getter that returns it still enables the split
      CeedBasisGetSymmetryTypeGrad1D(basis, &grad_symmetry);

      CheckEvenOddGrad(ceed, basis, num_elem, CEED_NOTRANSPOSE, label);
      CheckEvenOddGrad(ceed, basis, num_elem, CEED_TRANSPOSE, label);
      CeedSetContractUseEvenOdd(ceed, true);
      CheckApplyAdd(ceed, basis, num_elem, CEED_EVAL_GRAD, label);
      CeedSetContractUseEvenOdd(ceed, false);
      CeedBasisDestroy(&basis);
    }
  }

  CeedDestroy(&ceed);
  return 0;
}

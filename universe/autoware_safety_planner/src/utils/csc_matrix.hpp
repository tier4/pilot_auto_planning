// Copyright 2026 TIER IV, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef UTILS__CSC_MATRIX_HPP_
#define UTILS__CSC_MATRIX_HPP_

#include <Eigen/Sparse>
#include <autoware/osqp_interface/csc_matrix_conv.hpp>

#include <cstddef>

namespace autoware::safety_planner
{

//! The CSC arrays OSQP takes, from a compressed column-major sparse matrix (as products and
//! setFromTriplets leave it)
inline osqp_interface::CSC_Matrix to_csc(const Eigen::SparseMatrix<double> & matrix)
{
  osqp_interface::CSC_Matrix csc;
  const auto nnz = static_cast<std::size_t>(matrix.nonZeros());
  csc.m_vals.assign(matrix.valuePtr(), matrix.valuePtr() + nnz);
  csc.m_row_idxs.assign(matrix.innerIndexPtr(), matrix.innerIndexPtr() + nnz);
  csc.m_col_idxs.assign(matrix.outerIndexPtr(), matrix.outerIndexPtr() + matrix.outerSize() + 1);
  return csc;
}

}  // namespace autoware::safety_planner

#endif  // UTILS__CSC_MATRIX_HPP_

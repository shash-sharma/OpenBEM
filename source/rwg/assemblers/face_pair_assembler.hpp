// OpenBEM - Copyright (C) 2026 Shashwat Sharma

// This file is part of OpenBEM.

// OpenBEM is free software: you can redistribute it and/or modify it under the terms of the
// GNU General Public License as published by the Free Software Foundation, either version 3
// of the License, or (at your option) any later version.

// You should have received a copy of the GNU General Public License along with OpenBEM.
// If not, see <https://www.gnu.org/licenses/>.


/**
* @file
* Classes for assembling RWG-based BEM operator matrices.
*/

#ifndef BEM_RWG_FACE_PAIR_ASSEMBLER_H
#define BEM_RWG_FACE_PAIR_ASSEMBLER_H

#include <memory>
#include <vector>

#include "types.hpp"
#include "matrix/base.hpp"
#include "geometry/mesh/triangle_mesh.hpp"
#include "geometry/primitives/triangle.hpp"
#include "rwg/integrators/obs/base.hpp"
#include "rwg/integrators/obs/strategic.hpp"
#include "rwg/function_space.hpp"
#include "rwg/assemblers/base.hpp"
#include "rwg/assemblers/assembler_domain.hpp"


namespace bem::rwg
{

/**
* \addtogroup assm
* @{
*/

/**
* @brief Class for generating operator matrices for RWG observation and source functions.
*/
class FacePairAssembler: public OperatorAssemblerBase
{

    using base = OperatorAssemblerBase;

public:

    /**
    * @brief Constructs a `FacePairAssembler` for a given assembler domain.
    * @param[in] domain - Interaction domain over which the operator matrix is to be assembled.
    */
    FacePairAssembler(const AssemblerDomain& domain): domain_(domain) {};


    /**
    * @brief Assembles the operator matrix for a given operator object.
    * @param[out] mat - Matrix to store the assembled operator coefficients, with columns corresponding
    * to source degrees of freedom, and rows corresponding to observation degrees of freedom.
    * @param[in] op - Operator object that computes the coefficients to assemble into `mat`.
    * @param[in] k - Complex wavenumber.
    */
    void assemble(
        MatrixBase<Complex>& mat,
        const OperatorBase& op,
        const Complex k
        ) override;


    /**
    * @brief Assembles a set of operator matrices for given operators, avoiding redundant kernel evaluations.
    * @param[out] mats - Matrix pointers to store the assembled operator coefficients, with columns
    * corresponding to source degrees of freedom, and rows corresponding to observation degrees of freedom.
    * @param[in] ops - Operator object pointers that compute the coefficients to assemble into `mats`.
    * @param[in] k - Complex wavenumber.
    * @param[in] obs_integrator - Integration object for the observation triangle for all operators.
    */
    void assemble(
        std::vector<std::shared_ptr<MatrixBase<Complex>>>& mats,
        const std::vector<std::shared_ptr<OperatorBase>>& ops,
        const Complex k,
        ObsIntegratorBase& obs_integrator
        ) override;


    /**
    * @brief Prepares the matrix for assembly (e.g., resizing and preallocation).
    * @param[out] mat - Matrix to store the assembled operator coefficients, with columns corresponding
    * to source edges, and rows corresponding to observation edges.
    * @param[in] op - Operator object that computes the coefficients to be assembled into `mat`.
    */
    void prep_matrix(
        MatrixBase<Complex>& mat,
        const OperatorBase& op
        );


    /**
    * @brief Fills operator values in the matrix.
    * @param[out] mat - Matrix to store the assembled operator coefficients.
    * @param[in] op - Operator object that computes the coefficients to be assembled into `mat`.
    * @param[in] face_pair - Observation (first entry) and source (second entry) triangle index pair.
    * @param[in] values - Operator values for each pair of observation and source degrees of
    * freedom. An empty matrix means the operator declined this triangle pair, and nothing is filled.
    */
    void fill_matrix(
        MatrixBase<Complex>& mat,
        const OperatorBase& op,
        ConstEigRef<EigColVecN<Index, 2>> face_pair,
        ConstEigRef<EigMat<Complex>> values
        );


protected:

    const AssemblerDomain& domain_;

};

/**
* @}
*/

}

#ifndef BEM_LINKED
#include "rwg/assemblers/face_pair_assembler.cpp"
#endif

#endif

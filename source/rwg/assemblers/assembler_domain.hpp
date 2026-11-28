// OpenBEM - Copyright (C) 2026 Shashwat Sharma

// This file is part of OpenBEM.

// OpenBEM is free software: you can redistribute it and/or modify it under the terms of the
// GNU General Public License as published by the Free Software Foundation, either version 3
// of the License, or (at your option) any later version.

// You should have received a copy of the GNU General Public License along with OpenBEM.
// If not, see <https://www.gnu.org/licenses/>.


/**
* @file
* Assembler domains and index sets for assemblers.
*/

#ifndef BEM_RWG_ASSEMBLER_DOMAIN_H
#define BEM_RWG_ASSEMBLER_DOMAIN_H

#include <vector>
#include <optional>

#include "types.hpp"
#include "geometry/mesh/triangle_mesh.hpp"


namespace bem
{

/**
* \ingroup assm
* @{
*/

/**
* @brief Types of interaction between observation and source triangles.
*/
enum class AssemblerPattern
{
    ALL,
    SELF,
    ADJACENT,
    LISTED
};


/**
* @brief Class that defines and selects interactions between observation and source triangles.
*/
class AssemblerDomain
{
public:

    /**
    * @brief Constructs an `AssemblerDomain` from an assembler pattern on one mesh.
    * @param[in] mesh - Mesh holding both the observation and the source faces.
    * @param[in] pattern - Which pairs interact: `ALL`, `SELF` or `ADJACENT` (optional).
    * @param[in] face_mask - One entry per face: `true` includes the face, `false` excludes it, on
    * both the observation and the source side; empty includes all faces (optional).
    */
    AssemblerDomain(
        const TriangleMesh<3>& mesh,
        const AssemblerPattern pattern = AssemblerPattern::ALL,
        const std::vector<bool>& face_mask = {}
        );


    /**
    * @brief Constructs an `AssemblerDomain` over an observation and a source mesh.
    * @param[in] obs_mesh - Observation mesh.
    * @param[in] src_mesh - Source mesh.
    * @param[in] pairs - Observation (first row) and source (second row) face index pairs, or
    * `std::nullopt` for all pairs (optional).
    * @param[in] obs_mask - One entry per observation face: `true` includes the face, `false` excludes
    * it; empty includes all faces (optional).
    * @param[in] src_mask - One entry per source face: `true` includes the face, `false` excludes it;
    * empty includes all faces (optional).
    */
    AssemblerDomain(
        const TriangleMesh<3>& obs_mesh,
        const TriangleMesh<3>& src_mesh,
        const std::optional<EigMatNX<Index, 2>>& pairs = std::nullopt,
        const std::vector<bool>& obs_mask = {},
        const std::vector<bool>& src_mask = {}
        );


    /**
    * @brief Returns the observation mesh.
    * @return Observation mesh.
    */
    const TriangleMesh<3>& obs_mesh() const { return obs_mesh_; };


    /**
    * @brief Returns the source mesh.
    * @return Source mesh.
    */
    const TriangleMesh<3>& src_mesh() const { return src_mesh_; };


    /**
    * @brief Returns the pattern type of triangle pair interactions.
    * @return Assembler pattern.
    */
    AssemblerPattern pattern() const { return pattern_; };


    /**
    * @brief Returns the number of interacting triangle pairs.
    * @return Number of pairs.
    */
    Index num_pairs() const;


    /**
    * @brief Returns an interacting triangle pair.
    * @param[in] ii - Triangle pair index, from 0 to `num_pairs() - 1`.
    * @return Observation (first entry) and source (second entry) face index.
    */
    EigColVecN<Index, 2> face_pair(const Index ii) const;


    /**
    * @brief Returns the observation face indices involved in interactions.
    * @return Face indices.
    */
    const EigRowVec<Index>& obs_faces() const { return obs_faces_; };


    /**
    * @brief Returns the source face indices involved in interactions.
    * @return Face indices.
    */
    const EigRowVec<Index>& src_faces() const { return src_faces_; };


    /**
    * @brief Returns observation faces associated with the given degrees of freedom.
    * @param[in] dof - Degrees of freedom the `indices` refer to.
    * @param[in] indices - Indices of the `dof`.
    * @return Face indices.
    */
    EigRowVec<Index> obs_faces_of(const DofSpace dof, ConstEigRef<EigRowVec<Index>> indices) const
    { return faces_of(obs_mesh_, obs_mask_, dof, indices); };


    /**
    * @brief Returns source faces associated with the given degrees of freedom.
    * @param[in] dof - Degrees of freedom the `indices` refer to.
    * @param[in] indices - Indices of the `dof`.
    * @return Face indices.
    */
    EigRowVec<Index> src_faces_of(const DofSpace dof, ConstEigRef<EigRowVec<Index>> indices) const
    { return faces_of(src_mesh_, src_mask_, dof, indices); };


protected:

    /**
    * @brief Returns the faces of a mesh associated with given degrees of freedom.
    * @param[in] mesh - Mesh the indices refer to.
    * @param[in] mask - One entry per face of `mesh`, `true` for included faces.
    * @param[in] dof - Degrees of freedom the indices refer to.
    * @param[in] indices - Indices of the `dof`.
    * @return Face indices.
    */
    static EigRowVec<Index> faces_of(
        const TriangleMesh<3>& mesh,
        const std::vector<bool>& mask,
        const DofSpace dof,
        ConstEigRef<EigRowVec<Index>> indices
        );


    const TriangleMesh<3>& obs_mesh_;
    const TriangleMesh<3>& src_mesh_;
    AssemblerPattern pattern_ = AssemblerPattern::ALL;

    std::vector<bool> obs_mask_;
    std::vector<bool> src_mask_;

    EigRowVec<Index> obs_faces_;
    EigRowVec<Index> src_faces_;

    EigMatNX<Index, 2> pairs_;

};


/**
* @brief Data structure of index sets defining a block of a matrix.
*/
struct IndexSet
{
public:

    /**
    * @brief Constructs an `IndexSet` object with row and column index lists.
    * @param[in] rows - List of row indices.
    * @param[in] cols - List of column indices.
    */
    IndexSet(
        ConstEigRef<EigRowVec<Index>> rows,
        ConstEigRef<EigRowVec<Index>> cols
        ): rows_(rows), cols_(cols) {};


    /**
    * @brief Constructs an `IndexSet` object for a contiguous block.
    * @param[in] row_start - Starting row index.
    * @param[in] col_start - Starting column index.
    * @param[in] num_rows - Number of rows in the block.
    * @param[in] num_cols - Number of columns in the block.
    */
    IndexSet(
        const Index row_start,
        const Index col_start,
        const Index num_rows,
        const Index num_cols
        ):
        IndexSet(
            EigRowVec<Index>::LinSpaced(num_rows, row_start, row_start + num_rows - 1),
            EigRowVec<Index>::LinSpaced(num_cols, col_start, col_start + num_cols - 1)
            ) {};


    /**
    * @brief Returns a read-only reference to the row indices.
    * @return Read-only reference to row indices.
    */
    const EigRowVec<Index>& rows() const { return rows_; };


    /**
    * @brief Returns a read-only reference to the column indices.
    * @return Read-only reference to column indices.
    */
    const EigRowVec<Index>& cols() const { return cols_; };


    /**
    * @brief Returns the number of rows.
    * @return Number of rows.
    */
    Index num_rows() const { return rows_.size(); };


    /**
    * @brief Returns the number of columns.
    * @return Number of columns.
    */
    Index num_cols() const { return cols_.size(); };


protected:

    EigRowVec<Index> rows_;
    EigRowVec<Index> cols_;

};

/**
* @}
*/

}

#ifndef BEM_LINKED
#include "rwg/assemblers/assembler_domain.cpp"
#endif

#endif

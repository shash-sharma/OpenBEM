/**
* @file
* Classes for assembling RWG-based BEM operator matrix sub-blocks.
*/

#include "rwg/assemblers/block_assembler.hpp"

#include <vector>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "types.hpp"
#include "geometry/mesh/triangle_mesh.hpp"
#include "geometry/primitives/triangle.hpp"
#include "matrix/base.hpp"
#include "matrix/eigen_matrix.hpp"
#include "rwg/operators/base.hpp"
#include "rwg/integrators/obs/base.hpp"
#include "rwg/assemblers/base.hpp"
#include "rwg/assemblers/assembler_domain.hpp"


namespace bem::rwg
{

void BlockAssembler::set_indices(const IndexSet& index_set)
{

    index_set_ = index_set;

    row_map_.clear();
    col_map_.clear();

    for (Index ii = 0; ii < index_set_.num_rows(); ++ii)
        row_map_.insert({ index_set_.rows()[ii], ii });

    for (Index ii = 0; ii < index_set_.num_cols(); ++ii)
        col_map_.insert({ index_set_.cols()[ii], ii });

    return;

};


void BlockAssembler::assemble(
    MatrixBase<Complex>& mat,
    const OperatorBase& op,
    const Complex k
    )
{

    clear_cache();

    const EigRowVec<Index> obs_faces = domain_.obs_faces_of(op.obs_dof(), index_set_.rows());
    const EigRowVec<Index> src_faces = domain_.src_faces_of(op.src_dof(), index_set_.cols());

    assemble_from_faces(
        mat, op, k,
        obs_faces, src_faces,
        row_map_, col_map_,
        index_set_.num_rows(), index_set_.num_cols()
        );

    return;

};


void BlockAssembler::assemble(
    std::vector<std::shared_ptr<MatrixBase<Complex>>>& mats,
    const std::vector<std::shared_ptr<OperatorBase>>& ops,
    const Complex k,
    ObsIntegratorBase& obs_integrator
    )
{

    if (mats.size() != ops.size())
        throw std::invalid_argument(
            std::string("BlockAssembler::assemble(): `mats` must have been ") +
            std::string("initialized and have the same size as `ops`.")
            );

    for (auto& mat : mats)
        if (!mat)
            throw std::runtime_error(
                std::string("BlockAssembler::assemble(): Each matrix pointer in ") +
                std::string("`mats` must have been initialized before assembly.")
                );

    if (ops.empty())
        return;

    for (const auto& op : ops)
        if (op->obs_dof() != ops[0]->obs_dof() || op->src_dof() != ops[0]->src_dof())
            throw std::invalid_argument(
                "BlockAssembler::assemble(): All operators must have the same degrees of freedom."
                );

    const EigRowVec<Index> obs_faces = domain_.obs_faces_of(ops[0]->obs_dof(), index_set_.rows());
    const EigRowVec<Index> src_faces = domain_.src_faces_of(ops[0]->src_dof(), index_set_.cols());

    const Index num_src = src_faces.size();
    const Index num_pairs = obs_faces.size() * num_src;

    for (auto& mat : mats)
        mat->resize(index_set_.num_rows(), index_set_.num_cols());

    std::mutex mat_mutex;

#pragma omp parallel for
    for (Index ii = 0; ii < num_pairs; ++ii)
    {
        EigColVecN<Index, 2> face_pair;
        face_pair << obs_faces[ii / num_src], src_faces[ii % num_src];

        Triangle<3> obs_tri = domain_.obs_mesh().face_primitive(face_pair[0]);
        Triangle<3> src_tri = domain_.src_mesh().face_primitive(face_pair[1]);

        const std::vector<EigMat<Complex>> values = compute_face_pair(
            ops, k, obs_tri, src_tri, obs_integrator
            );

        std::lock_guard<std::mutex> lock (mat_mutex);
        for (Index jj = 0; jj < (Index) ops.size(); ++jj)
            fill_matrix(*mats[jj], *ops[jj], face_pair, values[jj], row_map_, col_map_);
    }

    for (auto& mat : mats)
        mat->assemble();

    return;

};


void BlockAssembler::assemble(
    MatrixBase<Complex>& mat,
    const OperatorBase& op,
    const Complex k,
    ConstEigRef<EigRowVec<Index>> local_rows,
    ConstEigRef<EigRowVec<Index>> local_cols
    )
{

    bool all_rows = (local_rows.size() == index_set_.num_rows());
    bool all_cols = (local_cols.size() == index_set_.num_cols());

    EigRowVec<Index> obs_faces;
    std::unordered_map<Index, Index> local_row_map;

    if (all_rows)
        obs_faces = domain_.obs_faces_of(op.obs_dof(), index_set_.rows());
    else
    {
        std::vector<Index> rows_global_vec;
        rows_global_vec.reserve(local_rows.size());
        for (Index ii = 0; ii < local_rows.size(); ++ii)
        {
            if (local_rows[ii] >= index_set_.num_rows())
                continue;
            Index global_idx = index_set_.rows()[local_rows[ii]];
            rows_global_vec.push_back(global_idx);
            local_row_map.insert({ global_idx, ii });
        }
        EigRowVec<Index> rows_global = Eigen::Map<const EigRowVec<Index>> (
            rows_global_vec.data(), rows_global_vec.size()
            );
        obs_faces = domain_.obs_faces_of(op.obs_dof(), rows_global);
    }

    EigRowVec<Index> src_faces;
    std::unordered_map<Index, Index> local_col_map;

    if (all_cols)
        src_faces = domain_.src_faces_of(op.src_dof(), index_set_.cols());
    else
    {
        std::vector<Index> cols_global_vec;
        cols_global_vec.reserve(local_cols.size());
        for (Index ii = 0; ii < local_cols.size(); ++ii)
        {
            if (local_cols[ii] >= index_set_.num_cols())
                continue;
            Index global_idx = index_set_.cols()[local_cols[ii]];
            cols_global_vec.push_back(global_idx);
            local_col_map.insert({ global_idx, ii });
        }
        EigRowVec<Index> cols_global = Eigen::Map<const EigRowVec<Index>> (
            cols_global_vec.data(), cols_global_vec.size()
            );
        src_faces = domain_.src_faces_of(op.src_dof(), cols_global);
    }

    assemble_from_faces(
        mat, op, k,
        obs_faces, src_faces,
        all_rows ? row_map_ : local_row_map,
        all_cols ? col_map_ : local_col_map,
        local_rows.size(), local_cols.size()
        );

    return;

};


void BlockAssembler::assemble_from_faces(
    MatrixBase<Complex>& mat,
    const OperatorBase& op,
    const Complex k,
    ConstEigRef<EigRowVec<Index>> obs_faces,
    ConstEigRef<EigRowVec<Index>> src_faces,
    const std::unordered_map<Index, Index>& active_row_map,
    const std::unordered_map<Index, Index>& active_col_map,
    const Index out_rows,
    const Index out_cols
    )
{

    const Index num_src = src_faces.size();
    const Index num_pairs = obs_faces.size() * num_src;

    mat.resize(out_rows, out_cols);

    if (use_integration_cache_)
    {
        std::lock_guard<std::mutex> lock (integration_cache_mutex_);
        if (integration_cache_op_ != &op || integration_cache_k_ != k)
        {
            integration_cache_.clear();
            integration_cache_op_ = &op;
            integration_cache_k_ = k;
        }
    }

    std::mutex mat_mutex;

#pragma omp parallel for
    for (Index ii = 0; ii < num_pairs; ++ii)
    {
        EigColVecN<Index, 2> face_pair;
        face_pair << obs_faces[ii / num_src], src_faces[ii % num_src];

        EigMat<Complex> values;
        bool cached = false;

        std::pair<Index, Index> pair_key (face_pair[0], face_pair[1]);

        if (use_integration_cache_)
        {
            std::lock_guard<std::mutex> lock (integration_cache_mutex_);
            auto it = integration_cache_.find(pair_key);
            if (it != integration_cache_.end())
            {
                values = it->second;
                cached = true;
            }
        }

        if (!cached)
        {
            Triangle<3> obs_tri = domain_.obs_mesh().face_primitive(face_pair[0]);
            Triangle<3> src_tri = domain_.src_mesh().face_primitive(face_pair[1]);

            values = op.compute(
                k, obs_tri, src_tri
                );

            if (use_integration_cache_)
            {
                std::lock_guard<std::mutex> lock (integration_cache_mutex_);
                integration_cache_.insert({ pair_key, values });
            }
        }

        {
            std::lock_guard<std::mutex> lock (mat_mutex);
            fill_matrix(mat, op, face_pair, values, active_row_map, active_col_map);
        }
    }

    mat.assemble();

    return;

};


void BlockAssembler::fill_matrix(
    MatrixBase<Complex>& mat,
    const OperatorBase& op,
    ConstEigRef<EigColVecN<Index, 2>> face_pair,
    ConstEigRef<EigMat<Complex>> values,
    const std::unordered_map<Index, Index>& active_row_map,
    const std::unordered_map<Index, Index>& active_col_map
    )
{

    if (values.size() == 0)
        return;

    const TriangleMesh<3>& obs_mesh = domain_.obs_mesh();
    const TriangleMesh<3>& src_mesh = domain_.src_mesh();

    if (op.obs_dof() == DofSpace::EDGE && op.src_dof() == DofSpace::EDGE)
    {
        for (uint8_t src_edge = 0; src_edge < 3; ++src_edge)
        {
            Index col = src_mesh.face_edges()(src_edge, face_pair[1]);
            auto icol = active_col_map.find(col);
            if (icol != active_col_map.end())
                for (uint8_t obs_edge = 0; obs_edge < 3; ++obs_edge)
                {
                    Index row = obs_mesh.face_edges()(obs_edge, face_pair[0]);
                    auto irow = active_row_map.find(row);
                    if (irow != active_row_map.end())
// #pragma omp critical
                        mat.add_value(irow->second, icol->second, values(obs_edge, src_edge));
                }
        }
    }

    else if (op.obs_dof() == DofSpace::FACE && op.src_dof() == DofSpace::EDGE)
    {
        Index row = active_row_map.at(face_pair[0]);
        for (uint8_t src_edge = 0; src_edge < 3; ++src_edge)
        {
            Index col = src_mesh.face_edges()(src_edge, face_pair[1]);
            auto icol = active_col_map.find(col);
            if (icol != active_col_map.end())
// #pragma omp critical
                mat.add_value(row, icol->second, values(0, src_edge));
        }
    }

    else if (op.obs_dof() == DofSpace::EDGE && op.src_dof() == DofSpace::FACE)
    {
        Index col = active_col_map.at(face_pair[1]);
        for (uint8_t obs_edge = 0; obs_edge < 3; ++obs_edge)
        {
            Index row = obs_mesh.face_edges()(obs_edge, face_pair[0]);
            auto irow = active_row_map.find(row);
            if (irow != active_row_map.end())
// #pragma omp critical
                mat.add_value(irow->second, col, values(obs_edge, 0));
        }
    }

    else if (op.obs_dof() == DofSpace::FACE && op.src_dof() == DofSpace::FACE)
    {
        Index row = active_row_map.at(face_pair[0]);
        Index col = active_col_map.at(face_pair[1]);
// #pragma omp critical
        mat.set_value(row, col, values(0, 0));
    }

    return;

};

}


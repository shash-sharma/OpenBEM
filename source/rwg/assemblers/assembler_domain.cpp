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

#include "rwg/assemblers/assembler_domain.hpp"

#include <vector>
#include <optional>
#include <utility>
#include <algorithm>
#include <stdexcept>

#include "types.hpp"
#include "geometry/mesh/triangle_mesh.hpp"


namespace bem
{

AssemblerDomain::AssemblerDomain(
    const TriangleMesh<3>& mesh,
    const PairPattern pair_pattern,
    const std::vector<bool>& face_mask
    ):
    AssemblerDomain(mesh, mesh, std::nullopt, face_mask, face_mask)
{

    pair_pattern_ = pair_pattern;

    if (pair_pattern_ == PairPattern::ALL)
        return;

    if (pair_pattern_ == PairPattern::LISTED)
        throw std::invalid_argument(
            "AssemblerDomain(): `LISTED` needs the constructor that takes a pair list."
            );

    else if (pair_pattern_ == PairPattern::SELF)
        pairs_ = obs_faces_.replicate(2, 1);

    else if (pair_pattern_ == PairPattern::ADJACENT)
    {
        std::vector<std::pair<Index, Index>> pairs;
        pairs.reserve(4 * obs_faces_.size());

        for (const Index face: obs_faces_)
        {
            pairs.emplace_back(face, face);

            for (Index ii = 0; ii < 3; ++ii)
            {
                const Index edge = mesh.face_edges()(ii, face);

                for (Index jj = 0; jj < 2; ++jj)
                {
                    const Index other = mesh.edge_faces()(jj, edge);

                    if (other != -1 && other != face && obs_mask_[other])
                        pairs.emplace_back(face, other);
                }
            }
        }

        pairs_.resize(2, pairs.size());

        for (Index ii = 0; ii < (Index) pairs.size(); ++ii)
        {
            pairs_(0, ii) = pairs[ii].first;
            pairs_(1, ii) = pairs[ii].second;
        }
    }

    return;

};


AssemblerDomain::AssemblerDomain(
    const TriangleMesh<3>& obs_mesh,
    const TriangleMesh<3>& src_mesh,
    const std::optional<EigMatNX<Index, 2>>& pairs,
    const std::vector<bool>& obs_mask,
    const std::vector<bool>& src_mask
    ):
    obs_mesh_(obs_mesh),
    src_mesh_(src_mesh),
    obs_mask_(obs_mask),
    src_mask_(src_mask)
{

    if (obs_mask_.empty())
        obs_mask_.assign(obs_mesh_.num_faces(), true);
    else if ((Index) obs_mask_.size() != obs_mesh_.num_faces())
        throw std::invalid_argument(
            "AssemblerDomain(): `obs_mask` must be empty or have one entry per observation face."
            );

    if (src_mask_.empty())
        src_mask_.assign(src_mesh_.num_faces(), true);
    else if ((Index) src_mask_.size() != src_mesh_.num_faces())
        throw std::invalid_argument(
            "AssemblerDomain(): `src_mask` must be empty or have one entry per source face."
            );

    std::vector<Index> obs_faces;
    std::vector<Index> src_faces;

    if (pairs.has_value())
    {
        pair_pattern_ = PairPattern::LISTED;

        std::vector<Index> kept;
        kept.reserve(pairs->cols());

        for (Index ii = 0; ii < pairs->cols(); ++ii)
            if (obs_mask_[(*pairs)(0, ii)] && src_mask_[(*pairs)(1, ii)])
                kept.push_back(ii);

        pairs_.resize(2, kept.size());
        obs_faces.reserve(kept.size());
        src_faces.reserve(kept.size());

        for (Index ii = 0; ii < (Index) kept.size(); ++ii)
        {
            pairs_.col(ii) = pairs->col(kept[ii]);
            obs_faces.push_back(pairs_(0, ii));
            src_faces.push_back(pairs_(1, ii));
        }

        std::sort(obs_faces.begin(), obs_faces.end());
        obs_faces.erase(std::unique(obs_faces.begin(), obs_faces.end()), obs_faces.end());

        std::sort(src_faces.begin(), src_faces.end());
        src_faces.erase(std::unique(src_faces.begin(), src_faces.end()), src_faces.end());
    }
    else
    {
        pair_pattern_ = PairPattern::ALL;

        for (Index face = 0; face < obs_mesh_.num_faces(); ++face)
            if (obs_mask_[face])
                obs_faces.push_back(face);

        for (Index face = 0; face < src_mesh_.num_faces(); ++face)
            if (src_mask_[face])
                src_faces.push_back(face);
    }

    obs_faces_ = Eigen::Map<const EigRowVec<Index>> (obs_faces.data(), obs_faces.size());
    src_faces_ = Eigen::Map<const EigRowVec<Index>> (src_faces.data(), src_faces.size());

    return;

};


Index AssemblerDomain::num_pairs() const
{

    Index num = 0;

    if (pair_pattern_ == PairPattern::ALL)
        num = obs_faces_.size() * src_faces_.size();
    else if (pair_pattern_ == PairPattern::SELF || pair_pattern_ == PairPattern::ADJACENT ||
             pair_pattern_ == PairPattern::LISTED)
        num = pairs_.cols();

    return num;

};


EigColVecN<Index, 2> AssemblerDomain::face_pair(const Index ii) const
{

    EigColVecN<Index, 2> face_pair;

    if (pair_pattern_ == PairPattern::ALL)
    {
        const Index num_src = src_faces_.size();
        face_pair << obs_faces_[ii / num_src], src_faces_[ii % num_src];
    }
    else if (pair_pattern_ == PairPattern::SELF || pair_pattern_ == PairPattern::ADJACENT ||
             pair_pattern_ == PairPattern::LISTED)
        face_pair = pairs_.col(ii);

    return face_pair;

};


EigRowVec<Index> AssemblerDomain::faces_of(
    const TriangleMesh<3>& mesh,
    const std::vector<bool>& mask,
    const DofSpace dof,
    ConstEigRef<EigRowVec<Index>> indices
    )
{

    std::vector<Index> faces;

    if (dof == DofSpace::EDGE)
    {
        faces.reserve(2 * indices.size());

        for (Index ii = 0; ii < indices.size(); ++ii)
            for (Index jj = 0; jj < 2; ++jj)
            {
                const Index face = mesh.edge_faces()(jj, indices[ii]);
                if (face != -1 && mask[face])
                    faces.push_back(face);
            }

        std::sort(faces.begin(), faces.end());
        faces.erase(std::unique(faces.begin(), faces.end()), faces.end());
    }
    else if (dof == DofSpace::FACE)
    {
        faces.reserve(indices.size());

        for (Index ii = 0; ii < indices.size(); ++ii)
            if (mask[indices[ii]])
                faces.push_back(indices[ii]);
    }
    else
        throw std::invalid_argument("AssemblerDomain::faces_of(): `dof` must be `EDGE` or `FACE`.");

    return Eigen::Map<const EigRowVec<Index>> (faces.data(), faces.size());

};

}

// OpenBEM - Copyright (C) 2026 Shashwat Sharma

// This file is part of OpenBEM.

// OpenBEM is free software: you can redistribute it and/or modify it under the terms of the
// GNU General Public License as published by the Free Software Foundation, either version 3
// of the License, or (at your option) any later version.

// You should have received a copy of the GNU General Public License along with OpenBEM.
// If not, see <https://www.gnu.org/licenses/>.


/**
* @file
* Classes defining operations associated with the RWG and related function spaces.
*/

#include "rwg/function_space.hpp"

#include <cmath>
#include <vector>
#include <functional>
#include <stdexcept>

#include <external/Eigen/Dense>

#include "types.hpp"
#include "constants.hpp"
#include "matrix/base.hpp"

#include "geometry/primitives/triangle.hpp"
#include "geometry/mesh/triangle_mesh.hpp"
#include "quadrature/triangle/base.hpp"


namespace bem
{

EigMatNX<Float, 3> Rwg::value(
    const Triangle<3>& tri,
    ConstEigRef<EigMatNX<Float, 3>> points,
    uint8_t idx
    )
{
    return (points.colwise() - tri.v((idx + 2) % 3)) * normalization(tri)[idx];
};


EigColVecN<Complex, 3> Rwg::test_field(
    const Triangle<3>& tri,
    std::function<EigMatNX<Complex, 3> (ConstEigRef<EigMatNX<Float, 3>>)> field_eval,
    TriangleQuadratureBase<3>& tri_quad
    )
{
    QuadratureData<3> qd = tri_quad.compute(tri);
    EigMatNX<Complex, 3> field = field_eval(qd.points);

    EigColVecN<Complex, 3> result = EigColVecN<Complex, 3>::Zero(3, 1);
    for (uint8_t edge = 0; edge < 3; ++edge)
    {
        result[edge] =
            ((
                value(tri, qd.points, edge).array() * field.array()
                ).colwise().sum().matrix() * qd.weights.transpose())[0];
    }
    return result;
};


EigMatNX<Complex, 3> Rwg::reconstruct_field(
    const TriangleMesh<3>& mesh,
    const MatrixBase<Complex>& coeffs,
    ConstEigRef<EigMatNX<Float, 3>> barycentric_coords
    )
{

    if (coeffs.num_cols() > 1)
        throw std::runtime_error("Rwg::reconstruct_field(): `coeffs` should be a column vector."
            );

    const Index num_points = barycentric_coords.cols();
    EigMatNX<Complex, 3> field = EigMatNX<Complex, 3>::Zero(3, num_points * mesh.num_faces());

    for (Index face = 0; face < mesh.num_faces(); ++face)
    {
        const Triangle<3> tri = mesh.face_primitive(face);
        const EigMatNX<Float, 3> points =
            mesh.vertices()(Eigen::placeholders::all, mesh.faces().col(face)) * barycentric_coords;

        for (uint8_t edge = 0; edge < 3; ++edge)
            field.middleCols(face * num_points, num_points) +=
                value(tri, points, edge) * coeffs.value(mesh.face_edges()(edge, face), 0);
    }

    return field;

};


EigMatNX<Complex, 3> Rwg::reconstruct_field_legacy(
    const TriangleMesh<3>& mesh,
    const MatrixBase<Complex>& coeffs,
    ConstEigRef<EigMatNX<Float, 3>> points
    )
{

    if (coeffs.num_cols() > 1)
        throw std::runtime_error("Rwg::reconstruct_field_legacy(): `coeffs` should be a column vector."
            );

    EigMatNX<Complex, 3> field = EigMatNX<Complex, 3>::Zero(3, points.cols());

    for (Index point = 0; point < points.cols(); ++point)
    {
        std::vector<Index> tags;
        std::vector<EigColVecN<Complex, 3>> sums;
        std::vector<Float> weights;

        for (Index face = 0; face < mesh.num_faces(); ++face)
        {
            Triangle<3> tri = mesh.face_primitive(face);

            if (!tri.point_in_triangle(points.col(point)))
                continue;

            EigColVecN<Complex, 3> face_field = EigColVecN<Complex, 3>::Zero();
            for (uint8_t edge = 0; edge < 3; ++edge)
            {
                Index idx = mesh.face_edges()(edge, face);
                face_field += value(tri, points.col(point), edge) * coeffs.value(idx, 0);
            }

            const Index tag = mesh.face_tags()[face];
            Index slot = (Index) tags.size();
            for (Index ii = 0; ii < (Index) tags.size(); ++ii)
                if (tags[ii] == tag)
                    slot = ii;

            if (slot == (Index) tags.size())
            {
                tags.push_back(tag);
                sums.push_back(EigColVecN<Complex, 3>::Zero());
                weights.push_back(0);
            }

            const Float weight = vertex_weight(tri, points.col(point));
            sums[slot] += weight * face_field;
            weights[slot] += weight;
        }

        for (Index ii = 0; ii < (Index) tags.size(); ++ii)
            field.col(point) += sums[ii] / weights[ii];
    }

    return field;

};


EigMatNX<Float, 3> NxRwg::value(
    const Triangle<3>& tri,
    ConstEigRef<EigMatNX<Float, 3>> points,
    uint8_t idx
    )
{
    return -(
        points.colwise() - tri.v((idx + 2) % 3)
        ).colwise().cross(tri.normal()) * normalization(tri)[idx];
};


EigColVecN<Complex, 3> NxRwg::test_field(
    const Triangle<3>& tri,
    std::function<EigMatNX<Complex, 3> (ConstEigRef<EigMatNX<Float, 3>>)> field_eval,
    TriangleQuadratureBase<3>& tri_quad
    )
{
    QuadratureData<3> qd = tri_quad.compute(tri);
    EigMatNX<Complex, 3> field = field_eval(qd.points);

    EigColVecN<Complex, 3> result = EigColVecN<Complex, 3>::Zero(3, 1);
    for (uint8_t edge = 0; edge < 3; ++edge)
    {
        result[edge] =
            ((
                value(tri, qd.points, edge).array() * field.array()
                ).colwise().sum().matrix() * qd.weights.transpose())[0];
    }
    return result;
};


EigMatNX<Complex, 3> NxRwg::reconstruct_field(
    const TriangleMesh<3>& mesh,
    const MatrixBase<Complex>& coeffs,
    ConstEigRef<EigMatNX<Float, 3>> barycentric_coords
    )
{

    if (coeffs.num_cols() > 1)
        throw std::runtime_error("NxRwg::reconstruct_field(): `coeffs` should be a column vector."
            );

    const Index num_points = barycentric_coords.cols();
    EigMatNX<Complex, 3> field = EigMatNX<Complex, 3>::Zero(3, num_points * mesh.num_faces());

    for (Index face = 0; face < mesh.num_faces(); ++face)
    {
        const Triangle<3> tri = mesh.face_primitive(face);
        const EigMatNX<Float, 3> points =
            mesh.vertices()(Eigen::placeholders::all, mesh.faces().col(face)) * barycentric_coords;

        for (uint8_t edge = 0; edge < 3; ++edge)
            field.middleCols(face * num_points, num_points) +=
                value(tri, points, edge) * coeffs.value(mesh.face_edges()(edge, face), 0);
    }

    return field;

};


EigMatNX<Complex, 3> NxRwg::reconstruct_field_legacy(
    const TriangleMesh<3>& mesh,
    const MatrixBase<Complex>& coeffs,
    ConstEigRef<EigMatNX<Float, 3>> points
    )
{

    if (coeffs.num_cols() > 1)
        throw std::runtime_error("NxRwg::reconstruct_field_legacy(): `coeffs` should be a column vector."
            );

    EigMatNX<Complex, 3> field = EigMatNX<Complex, 3>::Zero(3, points.cols());

    for (Index point = 0; point < points.cols(); ++point)
    {
        std::vector<Index> tags;
        std::vector<EigColVecN<Complex, 3>> sums;
        std::vector<Float> weights;

        for (Index face = 0; face < mesh.num_faces(); ++face)
        {
            Triangle<3> tri = mesh.face_primitive(face);

            if (!tri.point_in_triangle(points.col(point)))
                continue;

            EigColVecN<Complex, 3> face_field = EigColVecN<Complex, 3>::Zero();
            for (uint8_t edge = 0; edge < 3; ++edge)
            {
                Index idx = mesh.face_edges()(edge, face);
                face_field += value(tri, points.col(point), edge) * coeffs.value(idx, 0);
            }

            const Index tag = mesh.face_tags()[face];
            Index slot = (Index) tags.size();
            for (Index ii = 0; ii < (Index) tags.size(); ++ii)
                if (tags[ii] == tag)
                    slot = ii;

            if (slot == (Index) tags.size())
            {
                tags.push_back(tag);
                sums.push_back(EigColVecN<Complex, 3>::Zero());
                weights.push_back(0);
            }

            const Float weight = vertex_weight(tri, points.col(point));
            sums[slot] += weight * face_field;
            weights[slot] += weight;
        }

        for (Index ii = 0; ii < (Index) tags.size(); ++ii)
            field.col(point) += sums[ii] / weights[ii];
    }

    return field;

};


Complex Pulse::test_field(
    const Triangle<3>& tri,
    std::function<EigRowVec<Complex> (ConstEigRef<EigMatNX<Float, 3>>)> field_eval,
    TriangleQuadratureBase<3>& tri_quad
    )
{
    QuadratureData<3> qd = tri_quad.compute(tri);
    EigRowVec<Complex> field =
        field_eval(qd.points).array() *
        value(tri, qd.points).array();
    return (field * qd.weights.transpose())[0];
};


EigRowVec<Complex> Pulse::reconstruct_field(
    const TriangleMesh<3>& mesh,
    const MatrixBase<Complex>& coeffs,
    ConstEigRef<EigMatNX<Float, 3>> barycentric_coords
    )
{

    if (coeffs.num_cols() > 1)
        throw std::runtime_error("Pulse::reconstruct_field(): `coeffs` should be a column vector."
            );

    const Index num_points = barycentric_coords.cols();
    EigRowVec<Complex> field = EigRowVec<Complex>::Zero(1, num_points * mesh.num_faces());

    for (Index face = 0; face < mesh.num_faces(); ++face)
    {
        const Triangle<3> tri = mesh.face_primitive(face);
        const EigMatNX<Float, 3> points =
            mesh.vertices()(Eigen::placeholders::all, mesh.faces().col(face)) * barycentric_coords;

        field.middleCols(face * num_points, num_points) = value(tri, points) * coeffs.value(face, 0);
    }

    return field;

};


EigRowVec<Complex> Pulse::reconstruct_field_legacy(
    const TriangleMesh<3>& mesh,
    const MatrixBase<Complex>& coeffs,
    ConstEigRef<EigMatNX<Float, 3>> points
    )
{

    if (coeffs.num_cols() > 1)
        throw std::runtime_error("Pulse::reconstruct_field_legacy(): `coeffs` should be a column vector."
            );

    EigRowVec<Complex> field = EigRowVec<Complex>::Zero(1, points.cols());

    for (Index point = 0; point < points.cols(); ++point)
    {
        std::vector<Index> tags;
        std::vector<Complex> sums;
        std::vector<Float> weights;

        for (Index face = 0; face < mesh.num_faces(); ++face)
        {
            Triangle<3> tri = mesh.face_primitive(face);

            if (!tri.point_in_triangle(points.col(point)))
                continue;

            const Complex face_field = Pulse::value(tri, points.col(point))[0] * coeffs.value(face, 0);

            const Index tag = mesh.face_tags()[face];
            Index slot = (Index) tags.size();
            for (Index ii = 0; ii < (Index) tags.size(); ++ii)
                if (tags[ii] == tag)
                    slot = ii;

            if (slot == (Index) tags.size())
            {
                tags.push_back(tag);
                sums.push_back(0);
                weights.push_back(0);
            }

            const Float weight = vertex_weight(tri, points.col(point));
            sums[slot] += weight * face_field;
            weights[slot] += weight;
        }

        for (Index ii = 0; ii < (Index) tags.size(); ++ii)
            field[point] += sums[ii] / weights[ii];
    }

    return field;

};

}

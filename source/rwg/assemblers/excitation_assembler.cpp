// OpenBEM - Copyright (C) 2026 Shashwat Sharma

// This file is part of OpenBEM.

// OpenBEM is free software: you can redistribute it and/or modify it under the terms of the
// GNU General Public License as published by the Free Software Foundation, either version 3
// of the License, or (at your option) any later version.

// You should have received a copy of the GNU General Public License along with OpenBEM.
// If not, see <https://www.gnu.org/licenses/>.


/**
* @file
* Classes for assembling excitation vectors and matrices for RWG-based BEM systems.
*/

#include "rwg/assemblers/excitation_assembler.hpp"

#include "types.hpp"
#include "geometry/mesh/triangle_mesh.hpp"
#include "geometry/primitives/triangle.hpp"
#include "matrix/base.hpp"
#include "rwg/assemblers/assembler_domain.hpp"


namespace bem::rwg
{

void ExcitationAssembler::assemble(
    MatrixBase<Complex>& mat,
    ExcitationBase& exc,
    const Complex k
    )
{

    const TriangleMesh<3>& obs_mesh = domain_.obs_mesh();
    const EigRowVec<Index>& obs_faces = domain_.obs_faces();

    if (exc.obs_dof() == DofSpace::EDGE)
    {

        Index obs_num_edges = obs_mesh.num_edges();

        mat.resize(obs_num_edges, exc.num_excitations());
        mat.preallocate(obs_num_edges * exc.num_excitations());

        for (Index ii = 0; ii < obs_faces.size(); ++ii)
        {
            Index face = obs_faces[ii];
            Triangle<3> obs_tri = obs_mesh.face_primitive(face);

            EigMatNX<Complex, 3> values = exc.compute(k, obs_tri);

            for (Index col = 0; col < values.cols(); col++)
            {
                for (uint8_t edge = 0; edge < 3; edge++)
                {
                    Index row = obs_mesh.face_edges()(edge, face);
                    mat.add_value(row, col, values(edge, col));
                }
            }
        }

    }

    else if (exc.obs_dof() == DofSpace::FACE)
    {

        Index obs_num_faces = obs_mesh.num_faces();

        mat.resize(obs_num_faces, exc.num_excitations());
        mat.preallocate(obs_num_faces * exc.num_excitations());

        for (Index ii = 0; ii < obs_faces.size(); ++ii)
        {
            Index face = obs_faces[ii];
            Triangle<3> obs_tri = obs_mesh.face_primitive(face);

            EigMatNX<Complex, 1> values = exc.compute(k, obs_tri);

            for (Index rhs = 0; rhs < values.cols(); rhs++)
                mat.set_value(face, rhs, values(0, rhs));
        }

    }

    mat.assemble();

    return;

};

}


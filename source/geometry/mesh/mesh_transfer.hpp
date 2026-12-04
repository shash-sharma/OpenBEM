// OpenBEM - Copyright (C) 2026 Shashwat Sharma

// This file is part of OpenBEM.

// OpenBEM is free software: you can redistribute it and/or modify it under the terms of the
// GNU General Public License as published by the Free Software Foundation, either version 3
// of the License, or (at your option) any later version.

// You should have received a copy of the GNU General Public License along with OpenBEM.
// If not, see <https://www.gnu.org/licenses/>.


/**
* @file
* Mesh input and output.
*/

#ifndef GEOM_MESH_IO_H
#define GEOM_MESH_IO_H

#include <string>

#include "types.hpp"
#include "geometry/structure.hpp"
#include "geometry/mesh/triangle_mesh.hpp"


namespace bem
{

/**
* \ingroup mesh
* @{
*/

/**
* @brief Class that collects mesh input and output static methods.
*/
class MeshTransfer
{
public:

    /**
     * @brief Reads a GMSH v2 mesh file and populates a `TriangleMesh` in a `Structure`.
     * @param[out] structure - The `Structure` to populate with mesh data.
     * @param[in] msh_filename - Path to the GMSH v2 mesh file.
     * @param[in] decoupled_edges - If true, edges are unique to each face (optional).
     * @details
     * Each physical surface becomes a component, in ascending order of physical tag, and the face
     * tags of the mesh are the resulting component indices.
     */
    static void read_gmsh_v2(
        Structure<3>& structure,
        const std::string msh_filename,
        const bool decoupled_edges = false
        );


    /**
     * @brief Checks that each component of a mesh is manifold, makes the orientation of its faces
     * consistent, and flips every face of each closed component whose normals point inward.
     * @param[in,out] mesh - Mesh whose face tags are component indices.
     */
    static void validate(TriangleMesh<3>& mesh);


    /**
     * @brief Writes a GMSH v2 mesh file from a `TriangleMesh` in a `Structure`.
     * @param[in] structure - The `Structure` whose mesh is written to file.
     * @param[in] msh_filename - Path to the output GMSH v2 mesh file.
     * @param[in] extension - Custom file extension for the output mesh file (optional).
     */
    static void write_gmsh_v2(
        const Structure<3>& structure,
        const std::string msh_filename,
        const std::string extension = "msh"
        );


    /**
     * @brief Writes a GMSH v2 mesh file from a `TriangleMesh` in a `Structure` with a superimposed scalar field.
     * @param[in] structure - The `Structure` associated with the scalar field.
     * @param[in] msh_filename - Path to the output GMSH v2 mesh file.
     * @param[in] field - Scalar field to superimpose on the mesh.
     * @param[in] field_name - Name for the field (optional).
     * @param[in] field_plot_type - Either "nodes" (three values per mesh face, one at each of its
     * vertices, written as `$ElementNodeData`) or "elements" (one value per mesh face, written as
     * `$ElementData`) (optional).
     * @details
     * `field` must have three entries per mesh face, ordered by vertices and then faces, if
     * `field_plot_type` is "nodes", or one entry per mesh face if "elements".
     */
    static void write_gmsh_v2_scalar_field(
        const Structure<3>& structure,
        const std::string msh_filename,
        ConstEigRef<EigRowVec<Float>> field,
        std::string field_name = "scalar_field",
        const std::string field_plot_type = "nodes"
        );


    /**
     * @brief Writes a GMSH v2 mesh file from a `TriangleMesh` in a `Structure` with a superimposed vector field.
     * @param[in] structure - The `Structure` associated with the vector field.
     * @param[in] msh_filename - Path to the output GMSH v2 mesh file.
     * @param[in] field - Vector field to superimpose on the mesh.
     * @param[in] field_name - Name for the field (optional).
     * @param[in] field_plot_type - Either "nodes" (three values per mesh face, one at each of its
     * vertices, written as `$ElementNodeData`) or "elements" (one value per mesh face, written as
     * `$ElementData`) (optional).
     * @details
     * `field` must have three columns per mesh face, ordered by vertices and then faces, if
     * `field_plot_type` is "nodes", or one column per mesh face if "elements".
     */
    static void write_gmsh_v2_vector_field(
        const Structure<3>& structure,
        const std::string msh_filename,
        ConstEigRef<EigMatNX<Float, 3>> field,
        std::string field_name = "vector_field",
        const std::string field_plot_type = "nodes"
        );


private:

    /**
     * @brief Averages per-face vertex values over the faces that share each vertex on the same Gmsh
     * surface of the same component.
     * @param[in] structure - Structure whose mesh faces the values belong to.
     * @param[in] field - Values with three columns per face, ordered by vertices and then faces.
     * @return Angle-weighted averages, in the same layout as `field`.
     */
    static EigMat<Float> average_at_vertices(
        const Structure<3>& structure,
        ConstEigRef<EigMat<Float>> field
        );

};

/**
* @}
*/

}

#ifndef BEM_LINKED
#include "geometry/mesh/mesh_transfer.cpp"
#endif

#endif

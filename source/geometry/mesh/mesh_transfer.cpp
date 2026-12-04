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

#include "geometry/mesh/mesh_transfer.hpp"

#include <fstream>
#include <sstream>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <algorithm>
#include <numeric>
#include <string>
#include <map>
#include <utility>
#include <array>
#include <cmath>

#include <external/Eigen/Dense>

#include "types.hpp"
#include "geometry/structure.hpp"
#include "geometry/component.hpp"
#include "geometry/primitives/triangle.hpp"
#include "geometry/mesh/triangle_mesh.hpp"
#include "geometry/mesh/triangle_mesh_view.hpp"


namespace bem
{

void MeshTransfer::read_gmsh_v2(
    Structure<3>& structure,
    const std::string msh_filename,
    const bool decoupled_edges
    )
{

    std::ifstream file(msh_filename);
    if (!file.is_open())
        throw std::runtime_error("Could not open mesh file: " + msh_filename);

    // Check version and format
    std::string line;
    std::getline(file, line);
    if (line != "$MeshFormat")
        throw std::runtime_error("Invalid Gmsh file format: missing $MeshFormat header");

    std::getline(file, line); // version file-type data-size
    std::istringstream iss (line);
    float version;
    int file_type, data_size;
    iss >> version >> file_type >> data_size;

    if (version < 2.0 || version >= 3.0)
        throw std::runtime_error(".msh file version must be 2.x");

    std::getline(file, line); // $EndMeshFormat

    // First pass: count vertices, elements, surfaces, and physical names
    Index num_vertices = 0;
    Index num_faces = 0;

    bool in_elements = false;
    bool in_physical_names = false;

    std::map<Index, Index> surface_to_num_faces;
    std::map<Index, Index> physical_to_num_faces;
    std::map<Index, std::string> surface_names;

    uint8_t elm_map = 2;

    while (std::getline(file, line))
    {
        if (line == "$Nodes")
        {
            std::getline(file, line); // Read number of vertices
            num_vertices = std::stoll(line);
            continue;
        }
        if (line == "$EndNodes")
        {
            continue;
        }
        if (line == "$Elements")
        {
            in_elements = true;
            std::getline(file, line); // Skip number of elements line
            continue;
        }
        if (line == "$EndElements")
        {
            in_elements = false;
            continue;
        }
        if (line == "$PhysicalNames")
        {
            in_physical_names = true;
            std::getline(file, line); // Read number of physical names
            continue;
        }
        if (line == "$EndPhysicalNames")
        {
            in_physical_names = false;
            continue;
        }

        if (in_physical_names)
        {
            std::istringstream iss(line);
            Index dimension, tag;
            std::string name;
            iss >> dimension >> tag >> name;
            name.erase(std::remove(name.begin(), name.end(), '\"' ), name.end());
            if (dimension == 2)
                surface_names[tag - 1] = name;
            continue;
        }

        if (in_elements)
        {
            std::istringstream iss(line);
            Index elm_id, elm_type, num_tags, phys_tag, surf_tag;
            iss >> elm_id >> elm_type >> num_tags >> phys_tag >> surf_tag;
            phys_tag -= 1;
            surf_tag -= 1;

            // Only count faces of the given type
            if (elm_type == elm_map)
            {
                num_faces++;

                bool inserted_surface = surface_to_num_faces.insert(std::make_pair(surf_tag, 1)).second;
                if (!inserted_surface)
                    surface_to_num_faces[surf_tag]++;

                bool inserted_physical = physical_to_num_faces.insert(std::make_pair(phys_tag, 1)).second;
                if (!inserted_physical)
                    physical_to_num_faces[phys_tag]++;
            }
        }
    }

    std::map<Index, Index> component_index;
    std::vector<std::string> component_names;
    for (const auto& entry: physical_to_num_faces)
    {
        std::string group_name = "unnamed";
        if (surface_names.find(entry.first) != surface_names.end())
            group_name = surface_names[entry.first];

        component_index[entry.first] = component_names.size();
        component_names.push_back(group_name + "_physical_id_" + std::to_string(entry.first));
    }

    EigMatNX<Float, 3> vertices = EigMatNX<Float, 3>::Zero(3, num_vertices);
    EigMatNX<Index, 3> faces = EigMatNX<Index, 3>::Zero(3, num_faces);
    EigRowVec<Index> face_tags = EigRowVec<Index>::Zero(1, num_faces);

    std::map<Index, EigRowVec<Index>> surface_faces;
    std::map<Index, Index> surface_face_counters;
    for (auto& [key, value]: surface_to_num_faces)
    {
        surface_faces[key] = EigRowVec<Index>::Zero(1, value);
        surface_face_counters[key] = 0;
    }

    std::map<Index, EigRowVec<Index>> physical_faces;
    std::map<Index, Index> physical_face_counters;
    for (auto& [key, value]: physical_to_num_faces)
    {
        physical_faces[key] = EigRowVec<Index>::Zero(1, value);
        physical_face_counters[key] = 0;
    }

    // Second pass: read actual data
    file.clear();
    file.seekg(0);

    // Skip to $Nodes section
    while (std::getline(file, line) && line != "$Nodes") {}
    std::getline(file, line); // Skip number of vertices line

    // Read vertex coordinates
    Index vertex_idx = 0;
    while (std::getline(file, line) && line != "$EndNodes")
    {
        std::istringstream iss(line);
        Index vertex_id;
        Float x, y, z;
        iss >> vertex_id >> x >> y >> z;
        vertices.col(vertex_idx++) << x, y, z;
    }

    // Skip to $Elements section
    while (std::getline(file, line) && line != "$Elements") {}
    std::getline(file, line); // Skip number of elements line

    // Read faces
    Index face_idx = 0;
    while (std::getline(file, line) && line != "$EndElements")
    {
        std::istringstream iss(line);
        Index elm_id, elm_type, num_tags;
        iss >> elm_id >> elm_type >> num_tags;

        if (num_tags != 2)
            throw std::runtime_error(
                "Unexpected number of tags in file " + msh_filename + " for element " + std::to_string(elm_id)
            );

        std::vector<Index> tags (num_tags);
        for (Index ii = 0; ii < num_tags; ++ii)
            iss >> tags[ii];

        Index ptag = tags[0] - 1;
        Index stag = tags[1] - 1;

        // Only process faces of the given type
        if (elm_type == elm_map)
        {
            physical_faces[ptag][physical_face_counters[ptag]++] = face_idx;
            surface_faces[stag][surface_face_counters[stag]++] = face_idx;

            for (Index ii = 0; ii < 3; ++ii)
            {
                Index v;
                iss >> v;
                // Convert from 1-based to 0-based indexing
                faces(ii, face_idx) = v - 1;
            }
            face_tags[face_idx] = component_index[ptag];
            face_idx++;
        }
    }

    std::vector<Index> order (face_tags.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
        [&] (Index a, Index b) { return face_tags[a] < face_tags[b]; });

    std::vector<Index> new_pos_of_old(order.size());
    for (Index new_pos = 0; new_pos < (Index) order.size(); ++new_pos)
        new_pos_of_old[order[new_pos]] = new_pos;

    structure.mesh().set_data(vertices, faces, face_tags, decoupled_edges);
    validate(structure.mesh());

    for (auto& [key, value]: surface_faces)
        for (Index jj = 0; jj < value.size(); ++jj)
            value[jj] = new_pos_of_old[value[jj]];

    for (auto& [key, value]: physical_faces)
        for (Index jj = 0; jj < value.size(); ++jj)
            value[jj] = new_pos_of_old[value[jj]];

    for (const auto& [key, value]: surface_faces)
    {
        TriangleMeshView<3> view (structure.mesh(), value, "surface_id_" + std::to_string(key));
        Component<3> metacomp (view, PerfectDielectricMaterial(1, 1), "surface_id_" + std::to_string(key));
        structure.add_metacomponent(metacomp);
    }
    for (const auto& [key, value]: physical_faces)
    {
        const std::string& name = component_names[component_index[key]];
        TriangleMeshView<3> view (structure.mesh(), value, name);
        Component<3> comp (view, PerfectDielectricMaterial(1, 1), name);
        structure.add_component(comp);
    }

    return;

};


void MeshTransfer::validate(TriangleMesh<3>& mesh)
{

    Index num_components = 0;
    if (mesh.num_faces() > 0)
        num_components = mesh.face_tags().maxCoeff() + 1;

    EigRowVec<Index> face_count = EigRowVec<Index>::Zero(1, mesh.num_edges());
    for (Index face = 0; face < mesh.num_faces(); ++face)
        for (uint8_t kk = 0; kk < 3; ++kk)
            face_count[mesh.face_edges()(kk, face)] += 1;

    auto location = [&] (const Index edge) -> std::string
    {
        return "component " + std::to_string(mesh.face_tags()[mesh.edge_faces()(0, edge)]) +
            " at the edge between vertices " + std::to_string(mesh.edges()(0, edge)) + " and " +
            std::to_string(mesh.edges()(1, edge));
    };

    std::vector<bool> closed (num_components, true);

    for (Index edge = 0; edge < mesh.num_edges(); ++edge)
    {
        if (face_count[edge] == 1)
            closed[mesh.face_tags()[mesh.edge_faces()(0, edge)]] = false;
        else if (face_count[edge] > 2)
            throw std::invalid_argument(
                "MeshTransfer::validate(): non-manifold " + location(edge) + "."
                );
    }

    std::vector<bool> flipped (mesh.num_faces(), false);
    std::vector<bool> visited (mesh.num_faces(), false);

    auto direction = [&] (const Index face, const uint8_t kk) -> Index
    {
        Index result = -1;
        if (mesh.faces()(kk, face) == mesh.edges()(0, mesh.face_edges()(kk, face)))
            result = 1;
        if (flipped[face])
            result = -result;
        return result;
    };

    for (Index seed = 0; seed < mesh.num_faces(); ++seed)
    {
        if (visited[seed])
            continue;

        visited[seed] = true;
        std::vector<Index> surface { seed };

        for (Index pos = 0; pos < (Index) surface.size(); ++pos)
        {
            const Index face = surface[pos];

            for (uint8_t kk = 0; kk < 3; ++kk)
            {
                const Index edge = mesh.face_edges()(kk, face);
                if (face_count[edge] != 2)
                    continue;

                Index other = mesh.edge_faces()(0, edge);
                if (other == face)
                    other = mesh.edge_faces()(1, edge);

                uint8_t other_kk = 0;
                for (uint8_t jj = 0; jj < 3; ++jj)
                    if (mesh.face_edges()(jj, other) == edge)
                        other_kk = jj;

                const bool consistent = (direction(other, other_kk) != direction(face, kk));

                if (!visited[other])
                {
                    if (!consistent)
                        flipped[other] = true;
                    visited[other] = true;
                    surface.push_back(other);
                }
                else if (!consistent)
                    throw std::invalid_argument(
                        "MeshTransfer::validate(): non-orientable surface in " + location(edge) + "."
                        );
            }
        }
    }

    std::vector<Index> consistency_flips (num_components, 0);
    std::vector<Float> signed_volume (num_components, 0);

    for (Index face = 0; face < mesh.num_faces(); ++face)
    {
        const Index component = mesh.face_tags()[face];

        const EigColVecN<Float, 3> v0 = mesh.vertices().col(mesh.faces()(0, face));
        const EigColVecN<Float, 3> v1 = mesh.vertices().col(mesh.faces()(1, face));
        const EigColVecN<Float, 3> v2 = mesh.vertices().col(mesh.faces()(2, face));
        Float contribution = v0.dot(v1.cross(v2)) / 6;

        if (flipped[face])
        {
            consistency_flips[component] += 1;
            contribution = -contribution;
        }

        signed_volume[component] += contribution;
    }

    std::vector<bool> outward_flip (num_components, false);

    for (Index component = 0; component < num_components; ++component)
    {
        if (consistency_flips[component] > 0)
            std::cout << "MeshTransfer::validate(): [Warning] flipped " << consistency_flips[component]
                      << " faces of component " << component
                      << " to make its orientation consistent." << std::endl;

        if (closed[component] && signed_volume[component] < 0)
        {
            outward_flip[component] = true;
            std::cout << "MeshTransfer::validate(): [Warning] flipped every face of component "
                      << component << " to point outward." << std::endl;
        }
    }

    EigMatNX<Index, 3> oriented_faces = mesh.faces();
    bool any_flipped = false;

    for (Index face = 0; face < mesh.num_faces(); ++face)
    {
        if (flipped[face] != outward_flip[mesh.face_tags()[face]])
        {
            std::swap(oriented_faces(1, face), oriented_faces(2, face));
            any_flipped = true;
        }
    }

    if (any_flipped)
    {
        const EigMatNX<Float, 3> vertices = mesh.vertices();
        const EigRowVec<Index> face_tags = mesh.face_tags();
        mesh.set_data(vertices, oriented_faces, face_tags, mesh.decoupled_edges());
    }

    return;

};


void MeshTransfer::write_gmsh_v2(
    const Structure<3>& structure,
    const std::string msh_filename,
    const std::string extension
    )
{

    std::ofstream file(msh_filename + "." + extension);
    if (!file.is_open())
        throw std::runtime_error("Could not open file: " + msh_filename + "." + extension);

    // Write header
    file << "$MeshFormat\n";
    file << "2.2 0 8\n"; // Gmsh version 2.2, ASCII format, data size 8 bytes
    file << "$EndMeshFormat\n";

    // Write physical names
    file << "$PhysicalNames\n";
    file << structure.components().size() << "\n";
    for (Index ii = 0; ii < (Index) structure.components().size(); ++ii)
        file << "2 " << ii + 1 << " \"" << structure.components()[ii].name() << "\"\n";
    file << "$EndPhysicalNames\n";

    // Nodes
    file << "$Nodes\n";
    file << structure.mesh().num_vertices() << "\n";
    for (Index ii = 0; ii < structure.mesh().num_vertices(); ++ii)
    {
        const EigColVecN<Float, 3> v = structure.mesh().vertices().col(ii);
        file << (ii + 1) << " " << v[0] << " " << v[1] << " " << v[2] << "\n";
    }
    file << "$EndNodes\n";

    // Elements
    Index num_faces = 0;
    for (Index jj = 0; jj < (Index) structure.components().size(); ++jj)
        num_faces += structure.components()[jj].mesh_view().face_inds().size();

    file << "$Elements\n";
    file << num_faces << "\n";
    Index face_idx = 1;
    for (Index jj = 0; jj < (Index) structure.components().size(); ++jj)
    {
        for (Index ii = 0; ii < structure.components()[jj].mesh_view().face_inds().size(); ++ii)
        {
            const EigColVecN<Index, 3> fv = structure.mesh().faces().col(
                structure.components()[jj].mesh_view().face_inds()[ii]
                );
            file << face_idx++ << " 2 2 ";
            file << jj + 1 << " " << jj + 1 << " ";
            file << (fv[0] + 1) << " " << (fv[1] + 1) << " " << (fv[2] + 1) << "\n";
        }
    }
    file << "$EndElements\n";

    return;

};


void MeshTransfer::write_gmsh_v2_scalar_field(
    const Structure<3>& structure,
    const std::string msh_filename,
    ConstEigRef<EigRowVec<Float>> field,
    std::string field_name,
    const std::string field_plot_type
    )
{

    MeshTransfer::write_gmsh_v2(structure, msh_filename, "pos");

    const bool at_nodes = (field_plot_type == "nodes");
    const Index num_faces = structure.mesh().num_faces();

    Index values_per_face = 1;
    std::string section = "ElementData";
    if (at_nodes)
    {
        values_per_face = 3;
        section = "ElementNodeData";
    }

    if (field.size() != values_per_face * num_faces)
        throw std::invalid_argument(
            "MeshTransfer::write_gmsh_v2_scalar_field(): `field` must have " +
            std::to_string(values_per_face) + " entries per mesh face."
            );

    EigMat<Float> values = field;
    if (at_nodes)
        values = average_at_vertices(structure, values);

    std::ofstream file(msh_filename + ".pos", std::ios_base::app);
    if (!file.is_open())
        throw std::runtime_error("Could not open mesh file: " + msh_filename + ".pos");

    file << "$" << section << "\n";
    file << "1\n" << field_name << "\n";
    file << "1\n" << 0 << "\n";
    file << "4\n" << 0 << "\n" << 1 << "\n" << num_faces << "\n" << "0\n";
    for (Index face = 0; face < num_faces; ++face)
    {
        file << (face + 1);
        if (at_nodes)
            file << " " << values_per_face;
        for (Index ii = 0; ii < values_per_face; ++ii)
            file << " " << values(0, values_per_face * face + ii);
        file << "\n";
    }
    file << "$End" << section << "\n";

    return;

};


void MeshTransfer::write_gmsh_v2_vector_field(
    const Structure<3>& structure,
    const std::string msh_filename,
    ConstEigRef<EigMatNX<Float, 3>> field,
    std::string field_name,
    const std::string field_plot_type
    )
{

    const bool at_nodes = (field_plot_type == "nodes");
    const Index num_faces = structure.mesh().num_faces();

    Index values_per_face = 1;
    std::string section = "ElementData";
    if (at_nodes)
    {
        values_per_face = 3;
        section = "ElementNodeData";
    }

    if (field.cols() != values_per_face * num_faces)
        throw std::invalid_argument(
            "MeshTransfer::write_gmsh_v2_vector_field(): `field` must have " +
            std::to_string(values_per_face) + " columns per mesh face."
            );

    EigMat<Float> values = field;
    if (at_nodes)
        values = average_at_vertices(structure, values);

    MeshTransfer::write_gmsh_v2_scalar_field(
        structure, msh_filename, values.colwise().norm(), "scalar_field", field_plot_type
        );

    std::ofstream file(msh_filename + ".pos", std::ios_base::app);
    if (!file.is_open())
        throw std::runtime_error("Could not open mesh file: " + msh_filename + ".pos");

    file << "$" << section << "\n";
    file << "1\n" << field_name << "\n";
    file << "1\n" << 0 << "\n";
    file << "4\n" << 0 << "\n" << 3 << "\n" << num_faces << "\n" << "0\n";
    for (Index face = 0; face < num_faces; ++face)
    {
        file << (face + 1);
        if (at_nodes)
            file << " " << values_per_face;
        for (Index ii = 0; ii < values_per_face; ++ii)
        {
            const Index col = values_per_face * face + ii;
            file << " " << values(0, col) << " " << values(1, col) << " " << values(2, col);
        }
        file << "\n";
    }
    file << "$End" << section << "\n";

    return;

};


EigMat<Float> MeshTransfer::average_at_vertices(
    const Structure<3>& structure,
    ConstEigRef<EigMat<Float>> field
    )
{

    const TriangleMesh<3>& mesh = structure.mesh();

    std::vector<Index> surface (mesh.num_faces(), -1);
    for (Index ss = 0; ss < (Index) structure.metacomponents().size(); ++ss)
        for (const Index face : structure.metacomponents()[ss].mesh_view().face_inds())
            surface[face] = ss;

    std::map<std::array<Index, 3>, Index> slots;
    std::vector<Index> node_slot (3 * mesh.num_faces());
    for (Index face = 0; face < mesh.num_faces(); ++face)
        for (uint8_t kk = 0; kk < 3; ++kk)
        {
            const std::array<Index, 3> key { mesh.face_tags()[face], surface[face], mesh.faces()(kk, face) };
            node_slot[3 * face + kk] = slots.insert({ key, (Index) slots.size() }).first->second;
        }

    EigMat<Float> sums = EigMat<Float>::Zero(field.rows(), slots.size());
    EigRowVec<Float> weights = EigRowVec<Float>::Zero(1, slots.size());

    for (Index face = 0; face < mesh.num_faces(); ++face)
    {
        const Triangle<3> tri = mesh.face_primitive(face);
        for (uint8_t kk = 0; kk < 3; ++kk)
        {
            const EigColVecN<Float, 3> side_1 = tri.v((kk + 1) % 3) - tri.v(kk);
            const EigColVecN<Float, 3> side_2 = tri.v((kk + 2) % 3) - tri.v(kk);
            const Float angle = std::atan2(side_1.cross(side_2).norm(), side_1.dot(side_2));

            sums.col(node_slot[3 * face + kk]) += angle * field.col(3 * face + kk);
            weights[node_slot[3 * face + kk]] += angle;
        }
    }

    EigMat<Float> averaged (field.rows(), field.cols());
    for (Index node = 0; node < (Index) node_slot.size(); ++node)
        averaged.col(node) = sums.col(node_slot[node]) / weights[node_slot[node]];

    return averaged;

};

}

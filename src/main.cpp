#include "glm/ext/vector_float3.hpp"
#include "glm/geometric.hpp"
#include "polyscope/polyscope.h"
#include "polyscope/surface_mesh.h"
#include "obj_reader.h"
#include <iostream>
#include <algorithm>
#include <vector>
#include "polyscope/point_cloud.h"
#include <tuple>
#include <Eigen/Dense>
#include <set>
#include <chrono>

using namespace std;

std::vector<glm::vec3> vertices;
std::vector<std::vector<int>> faces;


void render(int R);

void callback() {
    static int R = 16;
    ImGui::SliderInt("Resolution", &R, 2, 128);
    if (ImGui::Button("Simplify"))
        render(R);
}

// Exo 2
void compute_bounding_box(const vector<glm::vec3> & vertices,glm::vec3& b_min,glm::vec3& b_max){
    float x_min = vertices[0][0];
    float y_min = vertices[0][1];
    float z_min = vertices[0][2];

    float x_max = vertices[0][0];
    float y_max = vertices[0][1];
    float z_max = vertices[0][2];
    int n = vertices.size();

    glm::vec3 vertex;
    for(int i = 0; i < n; i++)
    {
        vertex = vertices[i];
        if(x_min > vertex.x) x_min = vertex.x;
        if(y_min > vertex.y) y_min = vertex.y;
        if(z_min > vertex.z) z_min = vertex.z;

        if(x_max < vertex.x) x_max = vertex.x;
        if(y_max < vertex.y) y_max = vertex.y;
        if(z_max < vertex.z) z_max = vertex.z;
        
    }
    b_min = glm::vec3(x_min,y_min,z_min);
    b_max = glm::vec3(x_max,y_max,z_max);

}


glm::ivec3 get_grid_coord(const glm::vec3& p, const glm::vec3& b_min, float cell_size){
    
    glm::ivec3 g = floor((p-b_min) / cell_size) ;
    return g;
}

int vertices_association(vector<int> &vertex_cluster, const vector<glm::vec3>& vertices, const glm::vec3& b_min, float cell_size){
    int n = vertices.size();
    vertex_cluster = vector<int>(n);
    map< tuple<int,int,int>, int> coord_to_cell;
    int map_cpt = 0;
    glm::ivec3 g;
    for(int i = 0; i < n; i++)
    {
        g = get_grid_coord(vertices[i], b_min, cell_size);
        int x = int(g.x),y = int(g.y),z = int(g.z);
        tuple t3(x,y,z);

        auto iterator = coord_to_cell.find(t3);
        if( iterator != coord_to_cell.end())
            vertex_cluster[i] = iterator->second;
        else 
        {
            coord_to_cell[t3] = map_cpt;
            vertex_cluster[i] = map_cpt;
            map_cpt++;
        }
    }
    return map_cpt; 
}

void get_leaders(vector<glm::vec3>&simplifiedPoints, const vector<int>&vertex_cluster,const vector<glm::vec3>& vertices,int nbr_cell)
{
    simplifiedPoints = vector<glm::vec3>(nbr_cell,glm::vec3(0.f));
    vector<int> cpt(nbr_cell,0);
    int n = vertex_cluster.size();
    for(int i =0; i < n; i++)
    {
        int id = vertex_cluster[i];
        simplifiedPoints[id] += vertices[i]; 
        cpt[id]++;
    }

    for(int i =0; i < nbr_cell; i++)
        simplifiedPoints[i] /= cpt[i];
    
}

float get_faces_qem(const vector<int>& face, const vector<glm::vec3>& vertices, glm::vec3& n)
{
    int id0 = face[0],id1 = face[1],id2 = face[2];

    glm::vec3 v1 =  vertices[id0] - vertices[id1];
    glm::vec3 v2 =  vertices[id0] - vertices[id2];

    n = glm::cross(v1,v2);
    if (glm::length(n) < 1e-12f)   // triangle dégénéré
    {
        n = glm::vec3(0.0f);
        return 0.0f;
    }
    n = glm::normalize(n);
    return -(glm::dot(n,vertices[id0]));            // n.p0 + d = 0 , hence d = -n.p0
}

void compute_quadrics(vector<Eigen::Matrix4d>& Q, const vector<glm::vec3>& vertices, const vector<vector<int>>& faces, const vector<int>& vertex_cluster)
{
    for (const auto& face : faces)
    {
        glm::vec3 n;
        float d = get_faces_qem(face, vertices, n);

        Eigen::Vector4d p(n.x, n.y, n.z, d);        // Equation of the plane
        Eigen::Matrix4d K = p * p.transpose();

        Q[vertex_cluster[face[0]]] += K; 
        Q[vertex_cluster[face[1]]] += K; 
        Q[vertex_cluster[face[2]]] += K; 
    }
}

int get_leaders_qem(vector<glm::vec3>& qem_points, const vector<Eigen::Matrix4d>& Q, int nbr_cell, float cell_size)
{
    int fallback = 0;
    for(int i = 0; i< nbr_cell; i++)
    {
        Eigen::Matrix3d A = Q[i].topLeftCorner<3,3>();
        Eigen::Vector3d b = Q[i].topRightCorner<3,1>();

        Eigen::FullPivLU<Eigen::Matrix3d> lu(A);   // decomposition of A
        if (lu.isInvertible())
        {
            Eigen::Vector3d v = lu.solve(-b);      // resolve A v = -b
            glm::vec3 candidate((float)v.x(), (float)v.y(), (float)v.z());

            // distance test: keep the barycenter if the point is to far
            if (glm::length(candidate - qem_points[i]) < cell_size)
                qem_points[i] = candidate;
            else
                fallback++;
        }
        else
            fallback++;
    }
    return fallback;
}

bool all_diff(const vector<int>& v)
{
    set<int> s(v.begin(),v.end());
    return s.size() == v.size();
}

void rebuild_mesh(vector<vector<int>> &simplifiedFaces, const vector<int>& vertex_cluster, const vector<vector<int>>& faces)
{
    simplifiedFaces.clear();
    set<vector<int>> seen;
    for(const auto& face : faces)
    {
        vector<int> index(3,0);
        index[0] = vertex_cluster[face[0]];
        index[1] = vertex_cluster[face[1]];
        index[2] = vertex_cluster[face[2]];

        vector<int> key = index;
        if(all_diff(key))                           // Compare with a set 
        {
            sort(key.begin(),key.end());
            if(seen.insert(key).second)
                simplifiedFaces.push_back(index);
            
        }
    }
}


void render(int R)
{
    // Options
    polyscope::options::autocenterStructures = true;
    polyscope::view::windowWidth = 1024;
    polyscope::view::windowHeight = 1024;

    // Initialize polyscope
    polyscope::init();


    

    readOBJ("../data/mesh/bunny.obj", vertices, faces);
    auto mesh = polyscope::registerSurfaceMesh("input mesh", vertices, faces);


    // Exercice 1

    float x_min = vertices[0][0];
    float y_min = vertices[0][1];
    float z_min = vertices[0][2];

    float x_max = vertices[0][0];
    float y_max = vertices[0][1];
    float z_max = vertices[0][2];
    int n = vertices.size();
    glm::vec3 vertex;
    for(int i = 0; i < n; i++)
    {
        vertex = vertices[i];
        if(x_min > vertex.x) x_min = vertex.x;
        if(y_min > vertex.y) y_min = vertex.y;
        if(z_min > vertex.z) z_min = vertex.z;

        if(x_max < vertex.x) x_max = vertex.x;
        if(y_max < vertex.y) y_max = vertex.y;
        if(z_max < vertex.z) z_max = vertex.z;
        
    }

    // glm::vec3 b_min = glm::vec3(x_min,y_min,z_min);
    // glm::vec3 b_max = glm::vec3(x_max,y_max,z_max);
    // glm::vec3 b_dim = glm::vec3(b_max.x-b_min.x,b_max.y-b_min.y,b_max.z-b_min.z);

    // cout << "Number of vertices : " << vertices.size() << endl;
    // cout << "Number of faces : " << faces.size() << endl;
    // cout << "B dimensions : " << b_dim.x <<" * " << b_dim.y << " * " << b_dim.z << endl;


    //Exercice 3 test

    auto t0 = chrono::steady_clock::now();
    glm::vec3 b_min,b_max;
    compute_bounding_box(vertices, b_min, b_max);
    vector<int> vertex_cluster;
    float lx = b_max.x-b_min.x, ly = b_max.y-b_min.y, lz = b_max.z-b_min.z;
    
    float cell_size = max(max(lx,ly),lz)/R;

    int nbr_cell = vertices_association(vertex_cluster, vertices, b_min, cell_size);
    cout << "Number of cell : " << nbr_cell << endl;

    
    n = vertex_cluster.size();
    vector<float> val(n);
    
    for(int i = 0; i < n; i++) val[i] = (float) vertex_cluster[i];
    mesh->addVertexScalarQuantity("cluster id : ", val);

    // Exercice 4
    vector<glm::vec3> simplifiedPoints;
    get_leaders(simplifiedPoints, vertex_cluster,vertices, nbr_cell);


    // Exercice 4 QEM

    vector<Eigen::Matrix4d> Q(nbr_cell, Eigen::Matrix4d::Zero());
    compute_quadrics(Q, vertices, faces, vertex_cluster);

    vector<glm::vec3> qem_points = simplifiedPoints;  
    int fallback = get_leaders_qem(qem_points, Q, nbr_cell, cell_size);
    cout << "QEM : " << nbr_cell - fallback << " cells, barycenter : " << fallback << endl;

    auto* pc_bary = polyscope::registerPointCloud("barycenters", simplifiedPoints);
    pc_bary->resetTransform();
    auto* pc_qem = polyscope::registerPointCloud("qem", qem_points);
    pc_qem->resetTransform();


    //Exercice 5 

    // Exercice 5 test
    vector<vector<int>> simplifiedFaces;
    rebuild_mesh(simplifiedFaces, vertex_cluster, faces);

    auto t1 = chrono::steady_clock::now();     
    double ms = chrono::duration<double, milli>(t1 - t0).count();
    cout << "R = " << R << " | time : " << ms << " ms" << endl;

    cout << "Vertices : " << vertices.size() << " -> " << nbr_cell << endl;
    cout << "Faces   : " << faces.size() << " -> " << simplifiedFaces.size() << endl;

    auto* mesh_bary = polyscope::registerSurfaceMesh("simplified (barycenters)", simplifiedPoints, simplifiedFaces);
    mesh_bary->resetTransform();
    auto* mesh_qem = polyscope::registerSurfaceMesh("simplified (qem)", qem_points, simplifiedFaces);
    mesh_qem->resetTransform();
    

    mesh->resetTransform();

    // Add the callback
    polyscope::state::userCallback = callback;

    // Show the gui
    polyscope::show();


}

int main(int argc, char **argv) {

    // Options
    polyscope::options::autocenterStructures = true;
    polyscope::view::windowWidth = 1024;
    polyscope::view::windowHeight = 1024;

    // Initialize polyscope
    polyscope::init();


    readOBJ("../data/mesh/bunny.obj", vertices, faces);
    auto mesh = polyscope::registerSurfaceMesh("input mesh", vertices, faces);

    glm::vec3 b_min,b_max;

    compute_bounding_box(vertices, b_min, b_max);
    
    render(16);

    

    // Add the callback
    polyscope::state::userCallback = callback;

    // Show the gui
    polyscope::show();

    return 0;
}

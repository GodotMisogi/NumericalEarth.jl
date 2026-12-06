#####
##### Host-side fields of the ocean state, for maps and sections of a forward run
#####

"""
$(TYPEDSIGNATURES)

Geometry of the overturning across the rows of v-faces of `cpu_grid`: the wet face areas (m², `(Nx, Ny, Nz)`), the
mean latitude of each row's v-faces and the depth (m, negative) of the top of each level. Rows of a tripolar or
ORCA grid leave the latitude circles toward the northern fold, where `latitude` only labels the row.
"""
function row_overturning_geometry(cpu_grid)
    Nx, Ny, Nz = size(cpu_grid, (Center(), Face(), Center()))   # a folded northern boundary adds a row of v-faces
    face_area = [!inactive_node(i, j, k, cpu_grid, Center(), Face(), Center()) *
                 Δxᶜᶠᶜ(i, j, k, cpu_grid) * Δzᶜᶠᶜ(i, j, k, cpu_grid) for i in 1:Nx, j in 1:Ny, k in 1:Nz]
    latitude = [sum(φnode(i, j, 1, cpu_grid, Center(), Face(), Center()) for i in 1:Nx) / Nx for j in 1:Ny]
    depth = [znode(1, 1, k + 1, cpu_grid, Center(), Center(), Face()) for k in 1:Nz]
    return (; face_area, latitude, depth)
end

"""
$(TYPEDSIGNATURES)

Fields of the ocean state of `model` on the host, in single precision: surface temperature (°C), salinity
(g kg⁻¹), velocities (m s⁻¹) and free-surface displacement (m), `(Nx, Ny)`; and the global overturning streamfunction
across the rows of v-faces (Sv, `(Ny, Nz)`, at the top of each level, `rows` from [`row_overturning_geometry`](@ref)).
"""
function forward_state(model, rows)
    om = ocean_model(model)
    u, v = Array(interior(om.velocities.u)), Array(interior(om.velocities.v))
    Nz = size(v, 3)
    surface(f) = Float32.(Array(interior(f, :, :, Nz)))
    row_transport = dropdims(sum(rows.face_area .* v; dims = 1); dims = 1)   # (Ny, Nz), m³ s⁻¹
    return (; temperature = surface(om.tracers.T), salinity = surface(om.tracers.S),
              u = Float32.(u[:, :, Nz]), v = Float32.(v[:, axes(u, 2), Nz]),
              free_surface = Float32.(Array(interior(om.free_surface.displacement))[:, :, 1]),
              row_streamfunction = Float32.(-cumsum(row_transport; dims = 2) ./ 1e6))
end

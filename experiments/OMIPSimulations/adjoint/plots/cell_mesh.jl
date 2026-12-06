# Cells of a curvilinear grid as triangles for `mesh!` on a map: two per quadrilateral of corners, longitudes
# unwrapped about the first corner and split across the ±180° seam. `λc`, `φc` are the corner coordinates,
# `(Nx + 1, Ny + 1)`; cells where `d` is not finite are left out. Returns the points, the faces and each point's
# linear index into `d`.

using CairoMakie: Point2f

function cell_mesh(λc, φc, d)
    points = Point2f[]
    triangles = NTuple{3, Int}[]
    cell_index = Int[]
    linear = LinearIndices(d)
    for j in axes(d, 2), i in axes(d, 1)
        isfinite(d[i, j]) || continue
        λq = (λc[i, j], λc[i+1, j], λc[i+1, j+1], λc[i, j+1])
        φq = (φc[i, j], φc[i+1, j], φc[i+1, j+1], φc[i, j+1])
        λ₀ = mod(λq[1] + 180, 360) - 180
        λu = map(λ -> λ₀ + mod(λ - λq[1] + 180, 360) - 180, λq)
        shifts = [0.0]
        maximum(λu) > 180 && push!(shifts, -360.0)
        minimum(λu) < -180 && push!(shifts, 360.0)
        for shift in shifts
            n = length(points)
            append!(points, Point2f.(clamp.(λu .+ shift, -180, 180), φq))
            push!(triangles, (n + 1, n + 2, n + 3), (n + 1, n + 3, n + 4))
            append!(cell_index, fill(linear[i, j], 4))
        end
    end
    faces = isempty(triangles) ? zeros(Int, 0, 3) : permutedims(reduce(hcat, collect.(triangles)))
    return points, faces, cell_index
end

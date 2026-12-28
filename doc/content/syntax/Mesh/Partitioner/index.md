# Partitioner System

The Partitioner System allows the developer to control the partitioning process
to split up a mesh among two or more processors. Marlin adds the [/DomainPartitioner.md],
which overlays a uniform grid of processor cells on the mesh and assigns all elements in a cell
to one processor. Its grid is set by its own `nx`, `ny` and `nz` (or by a balanced factorization
of the number of partitions when their product differs from it), not by the
[Domain](syntax/Domain/index.md) decomposition.

!syntax list /Mesh/Partitioner objects=True actions=False subsystems=False

!syntax list /Mesh/Partitioner objects=False actions=False subsystems=True

!syntax list /Mesh/Partitioner objects=False actions=True subsystems=False

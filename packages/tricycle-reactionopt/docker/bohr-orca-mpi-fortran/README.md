# Bohr ORCA snapshot requirements

Bohr captures the prepared interactive environment as an image snapshot. The
current substrate worker uses `worker.sh` from this directory; it does not build
an image from a Dockerfile. The image digest, project, machine type, and worker
script path belong in each Bohr request and run receipt.

The snapshot must contain ORCA and a Fortran-enabled Open MPI 4.1.8 installation
at `/opt/openmpi/4.1.8-fortran`. Its default `mpirun` must resolve to that
installation, and `mpifort --showme` must link against the same library tree.
The worker checks the launcher path before unpacking the bound chemistry runtime.
Persistent image configuration, rather than an interactive shell's temporary
exports, must select the MPI installation.

Before continuing a stopped Gaussian/ORCA batch, run a representative ORCA
single-point smoke using an accepted Gaussian geometry. Require normal ORCA
termination, a finite final energy, and no `MPI_Type_match_size` failure. The
[hybrid recovery guide](../../README.md#hybrid-pbs-and-bohr-substrate-campaign)
then revalidates existing Gaussian results and builds ORCA-only continuation
partitions without repeating accepted optimizations.

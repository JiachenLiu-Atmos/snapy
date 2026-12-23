Output and Postprocessing
=========================

Snapy provides flexible output options for simulation results.

Output Formats
--------------

NetCDF Output
~~~~~~~~~~~~~

The default output format is NetCDF4:

.. code-block:: python

    import snapy

    options = snapy.MeshBlockOptions.from_yaml("config.yaml")
    block = snapy.MeshBlock(options)
    vars, time = block.initialize({})

    # Generate output
    block.make_outputs(vars, time)

Output files are named::

    <basename>.out<id>.<timestamp>.nc

For example::

    simulation.out1.00001.nc
    simulation.out2.00001.nc

Reading NetCDF Output
~~~~~~~~~~~~~~~~~~~~~

Read output files using netCDF4-python:

.. code-block:: python

    from netCDF4 import Dataset
    import numpy as np

    # Open output file
    nc = Dataset("simulation.out1.00001.nc", "r")

    # Read variables
    time = nc.variables["time"][:]
    density = nc.variables["rho"][:]
    velocity = nc.variables["vel1"][:]
    pressure = nc.variables["press"][:]

    # Print dimensions
    print(f"Time steps: {len(time)}")
    print(f"Density shape: {density.shape}")

    nc.close()

NCZarr Output
~~~~~~~~~~~~~

``type: nczarr`` writes Zarr v2 stores through netCDF-C, so zarr and xarray can
read them without netCDF-C. It is a build option, off by default, and needs
netCDF-C 4.8.1 or later built with NCZarr:

.. code-block:: bash

    nc-config --version --has-nczarr   # must say yes
    cmake -B build -DNCZARR=ON

A deck that asks for ``nczarr`` in a build without it is refused at setup.

.. code-block:: yaml

    outputs:
      - type: nczarr
        variables: [prim]
        dt: 300.

Every block writes one store (a directory) per output time::

    <basename>.block<rank>.out<id>.<number>.zarr

The stores hold the variables, coordinates and attributes of the per-block
NetCDF files, in single precision by default (``precision: float64`` writes
double). They are never combined: ``combine: true`` is refused. ``time`` has
length 1. A field is stored uncompressed, in chunks that span all of x1 and at
most 256 x 256 cells in x3 and x2. ``x1_slice``, ``x2_slice`` and ``x3_slice``
work as for ``netcdf``; a block that holds none of the selected cells writes no
store.

Open a store with zarr-python or xarray. The stores carry no consolidated
metadata:

.. code-block:: python

    import xarray as xr
    import zarr

    store = "simulation.block0.out0.00000.zarr"

    group = zarr.open_group(store, mode="r")
    rho = group["rho"][0]          # (x1, x3, x2)

    ds = xr.open_dataset(store, engine="zarr", consolidated=False,
                         decode_times=False)

The absolute output path must not contain ``#``, neither in a directory nor in
the deck's file name, which gives the basename: netCDF-C opens the store through
a URL and would end the path there. Such an ``nczarr`` entry is refused at
setup, with the path in the message. Spaces and ``%`` are fine, and the other
formats accept ``#``.

``tests/test_nczarr_python.py`` checks the stores against the NetCDF output of
the same run; its header says how to run it on a machine with one GPU.

TorchScript Output
~~~~~~~~~~~~~~~~~~

For internal use, Snapy can save tensors in TorchScript format:

.. code-block:: python

    import torch

    # Save tensors
    class TensorModule(torch.nn.Module):
        def __init__(self, tensors):
            super().__init__()
            for name, tensor in tensors.items():
                self.register_buffer(name, tensor)

    module = TensorModule({"hydro_w": vars["hydro_w"]})
    scripted = torch.jit.script(module)
    scripted.save("output.pt")

    # Load tensors
    loaded = torch.jit.load("output.pt")
    hydro_w = loaded.hydro_w

ADIOS2 Output
~~~~~~~~~~~~~

With the build option ``ADIOS2=ON`` (off by default; point ``CMAKE_PREFIX_PATH``
or ``ADIOS2_ROOT`` at an ADIOS2 2.10 install built with SST and, for CUDA
builds, CUDA), an output block can write BP5 files or an SST stream:

.. code-block:: yaml

    outputs:
      - type: adios2
        variables: [prim]
        dt: 300.
        engine: BP5          # BP5 (file, default) or SST (live stream)
        precision: float32   # or float64
        engine_params: {}    # the engine's own parameters, by name

Every process writes one stream, ``<basename>.<fileid>[.r<process>].bp`` (no
suffix when the run has one process), shared by its local blocks, with the
ADIOS2 step as the time axis: each write is one step carrying ``time`` and
``file_number``, every local block Put at its global offset, and the step
committed once every local block of the process has checked in (the tail
process of an uneven decomposition included). Beside the stream the writer
puts ``<basename>.<fileid>[.r<process>].index.json`` after the first step
commits, with the process, the layout, the precision, every variable's global
shape and, per local block, its rank, local index, face and the start and
count the block wrote. The same values sit on the stream as attributes
(``layout``, ``time_axis``, ``precision``, ``process``, ``block_ranks``,
``faces``; per variable ``<name>/global_shape``; per block
``<name>/r<rank>/start`` and ``<name>/r<rank>/count``). A step of the output
is committed when every process stream has it, so a reader takes the minimum
step count over the streams. The single shared dataset of an MPI build is a
follow-up; until then readers assemble the process streams from the index
files.

Layout. Cells are one global array ``[x1, x3, x2]`` per step (``[time, x1, x3,
x2]`` across steps), each block at its global offset, with the coordinates
``x1``, ``x2``, ``x3`` written once per block. On the cubed sphere every global
array carries a face axis, ``[x1, face, x3, x2]``, with each panel's block at
``(x1, face, x3, x2)``; ``x2`` and ``x3`` are then the panel-local angles, the
same on every face, and ``lon`` and ``lat`` are written once as ``[face, x3,
x2]`` arrays. The 3 x 2 panel mosaic of the combined NetCDF and PNetCDF files
is not used by the ADIOS2 output. Refused at setup, by name: ``include_ghost_zones``
(the ghost rows of neighbouring blocks would overlap in the global array), an
``engine`` other than ``BP5`` or ``SST``, and, on the cubed sphere, the
horizontal face grids (``x2`` and ``x3`` face axes) until a per-panel face axis
is designed. ``precision: float64`` writes every variable, the coordinates
included, as float64; the default is float32; ``time`` is always float64.

Device-resident fields. The sink takes the fields where the model holds them:
on a CUDA run with an ADIOS2 built with CUDA every field is Put from device
memory (no host copy); with an ADIOS2 built without CUDA the sink copies the
field to the host first. Nothing in the deck selects this. ADIOS2 copies a
device buffer on the CUDA default stream, which does not wait for torch's
streams, so the sink synchronizes the device before each device Put; a
``StatsLevel: "0"`` case in ``tests/test_adios2_sst.cpp`` guards that
ordering (with the default statistics ADIOS2's own min/max pass happens to
synchronize the device as well, which would hide a missing wait).

Restart. A BP5 stream appends on a restart. The writer numbers every record
it emits (``file_number``) and the restart file restores that counter, so the
store keeps exactly the first ``file_number`` records and the run appends
after them: records written past the last restart dump by the run that died
are overwritten by the replay, as the NetCDF file numbering overwrites them. A
store with fewer steps than the restart counter is refused by name. SST is a
live stream and always starts fresh.

SST. The stream is opened with ``RendezvousReaderCount 0``, ``QueueLimit 3``,
``QueueFullPolicy Discard``, ``ReserveQueueLimit 1`` and ``MarshalMethod BP5``
(``engine_params`` overrides any of them): the model never waits for a reader,
a reader may attach late, and a slow reader cannot stall the model (it loses
steps instead). The queue holds at most three steps of the output payload per
process stream. A reader that attaches while the stream is open is admitted
by the writer inside its next output step (SST services late registrations in
``EndStep``), so it joins at the next output, at the earliest with the newest
kept step; a reader that must see the first step asks for it with
``engine_params: {RendezvousReaderCount: "1"}``, which holds the first output
until a reader is attached. With a reader attached, the step that would
overfill the queue is the one dropped (ADIOS2 discards the newest step then,
the oldest when no reader is attached); closing the stream delivers the
queued steps to an attached reader first. A reader that dies without closing
(killed) leaves the writer to finish on its own. ``tests/test_adios2_sst.cpp``
holds one test per promise, with a C++ reader in a child process linked to
the same ADIOS2 as the writer (SST serves one control manager per process, so
the reader cannot share the writer's process): no reader; a rendezvous reader
from ``engine_params`` receiving every step bitwise; a late reader joining at
the next step; a slow reader losing steps while the writer never waits; the
reader killed mid-stream; and, on a CUDA build, a field produced on a
non-default torch stream read back bitwise from BP5.

Reading. ``examples/adios2_reader.py`` assembles a BP5 output from its process
streams and ``examples/adios2_sst_reader.py`` follows a running SST output;
both use the adios2 Python bindings:

.. code-block:: python

    import sys; sys.path.insert(0, "examples")
    from adios2_reader import Run

    run = Run("out", "simulation", "out1")
    print(run.steps, run.variables())
    rho = run.read("rho")        # [x1, x3, x2] or [x1, face, x3, x2]
    lon = run.read("lon")        # [face, x3, x2] on the cubed sphere

.. code-block:: bash

    python examples/adios2_reader.py out simulation out1 rho
    python examples/adios2_sst_reader.py out simulation out1 --timeout 60

The SST reader must use the adios2 Python bindings of the ADIOS2 version the
writer links: BP5 files read across versions, an SST stream does not.


Output Variables
----------------

Standard Variables
~~~~~~~~~~~~~~~~~~

Snapy outputs these standard hydrodynamic variables:

* ``rho``: Density (kg/m³)
* ``vel1``: Velocity in x1 direction (m/s)
* ``vel2``: Velocity in x2 direction (m/s)
* ``vel3``: Velocity in x3 direction (m/s)
* ``press``: Pressure (Pa)
* ``temp``: Temperature (K, if applicable)

Primitive Statistics
~~~~~~~~~~~~~~~~~~~~

Use ``prim_stat`` to output time-weighted hydro primitive statistics over each
output interval:

.. code-block:: yaml

    outputs:
      - type: netcdf
        variables: [prim_stat]
        dt: 300.

This writes mean and population standard deviation fields such as
``rho_mean``, ``rho_std``, ``press_mean``, ``press_std``, ``vel1_mean``,
``vel2_mean``, ``vel3_mean``, ``vel1_std``, ``vel2_std``, and ``vel3_std``.

Use ``scalar_stat`` to output time-weighted scalar primitive statistics over
the same cadence. Scalar statistic names follow the scalar primitive names, for
example ``r_tracer_a_mean`` and ``r_tracer_a_std``.

Slice Output
~~~~~~~~~~~~

Set a list of coordinates on a NetCDF output to stack selected planes in one
file. Even a single coordinate uses list syntax:

.. code-block:: yaml

    outputs:
      - type: netcdf
        variables: [prim]
        x1_slice: [75000., 150000., 225000.]
        dt: 300.
      - type: netcdf
        variables: [prim]
        x3_slice: [0.0]
        dt: 300.

Coordinates must be strictly increasing and inside the lower-inclusive,
upper-exclusive global bounds. Each coordinate selects its containing cell;
the output coordinate is that cell's center, without interpolation. Lists on
multiple axes select their Cartesian product. An empty list disables slicing.
A slice cannot be combined with a sum on the same axis. Blocks with no selected
cells are omitted; block combining assembles the lists in coordinate order.
Face-staggered variables along a sliced axis sample the selected cells' lower
faces, recorded separately in the face coordinate. No intervening cells or
faces are written. Slice lists work with ``type: netcdf`` and, per block, with
``type: nczarr``; the collective ``pnetcdf`` writer does not support them.

Slice implementation choices
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Athena++ accepts one coordinate per axis. Its ``SliceOutputData`` selects the
containing cell and copies it into a smaller ``AthenaArray``. The HDF5 writer
counts participating mesh blocks, gathers those counts across MPI ranks, and
packs the selected data into output buffers. See the upstream
`output transforms <https://github.com/PrincetonUniversity/athena-public-version/blob/master/src/outputs/outputs.cpp>`_
and `HDF5 writer <https://github.com/PrincetonUniversity/athena-public-version/blob/master/src/outputs/athena_hdf5.cpp>`_.

.. list-table:: Strategies for several planes
   :header-rows: 1
   :widths: 25 35 40

   * - Strategy
     - Advantage
     - Cost
   * - Separate output per plane
     - Reuses single-plane output directly.
     - Produces separate files and repeats diagnostic loading.
   * - Gather lists in the output transform (implemented)
     - Keeps selection together and reuses the existing writer. Multiple axes
       compose naturally; unequal block contributions have explicit offsets.
     - Allocates a selected array for each sliced axis, then packs it again
       for NetCDF output.
   * - Gather directly into the writer buffer
     - Eliminates the intermediate selected arrays.
     - Moves selection into each writer and complicates sums, reduced fields,
       face coordinates, and non-NetCDF formats.
   * - Select on the tensor's device before copying to CPU
     - Transfers only requested cells from GPU to host.
     - Requires changes across field/diagnostic loaders and handling of their
       different axis layouts. Arbitrary index lists still require gathering.

The implemented approach is the smallest extension of the existing transform
pipeline. It does not eliminate the full-field CPU copy already performed by
Snapy's tensor-to-AthenaArray adapters. Direct writer packing reduces CPU
copies; selecting before the device-to-host transfer is the more substantial
GPU optimization. These are architectural comparisons, not benchmark results.

Double-Precision Output
~~~~~~~~~~~~~~~~~~~~~~~

NetCDF output is single precision by default. Set ``double_precision`` on an
output block to write ``NC_DOUBLE`` instead:

.. code-block:: yaml

    outputs:
      - type: netcdf
        variables: [prim]
        double_precision: true
        dt: 300.

Only the ``netcdf`` writer implements it; a ``pnetcdf`` block with
``double_precision: true`` is refused at construction.

Tracer Species
~~~~~~~~~~~~~~

For simulations with tracer species:

* ``species_<name>``: Mass or mole fraction of species

Derived Quantities
~~~~~~~~~~~~~~~~~~

You can compute derived quantities in postprocessing:

.. code-block:: python

    from netCDF4 import Dataset
    import numpy as np

    nc = Dataset("simulation.out1.00001.nc", "r")

    # Read primitive variables
    rho = nc.variables["rho"][:]
    vel1 = nc.variables["vel1"][:]
    vel2 = nc.variables["vel2"][:]
    vel3 = nc.variables["vel3"][:]
    press = nc.variables["press"][:]

    # Compute kinetic energy
    ke = 0.5 * rho * (vel1**2 + vel2**2 + vel3**2)

    # Compute Mach number (gamma = 1.4)
    gamma = 1.4
    sound_speed = np.sqrt(gamma * press / rho)
    velocity_mag = np.sqrt(vel1**2 + vel2**2 + vel3**2)
    mach = velocity_mag / sound_speed

    # Compute vorticity (2D example)
    dvdx = np.gradient(vel2, axis=2)
    dudy = np.gradient(vel1, axis=1)
    vorticity = dvdx - dudy

    nc.close()

Combining Output Files
----------------------

Use pd-combine Utility
~~~~~~~~~~~~~~~~~~~~~~

Combine time series and multiple output streams:

.. code-block:: bash

    # Combine output streams 1, 2, 3
    pd-combine 1,2,3

    # Combine with custom name
    pd-combine 1,2,3 -o results

    # Combine in a specific directory
    pd-combine 1,2,3 -d output/

Python API
~~~~~~~~~~

.. code-block:: python

    from snapy.api.pd_combine import CombineTimeseries, CombineFields

    # Combine time series for a field
    stamps = ["00001", "00002", "00003", "00004", "00005"]
    CombineTimeseries("simulation", "out1", stamps, path="./output")

    # Combine multiple fields
    CombineFields("simulation", "1,2,3", "combined", path="./output")

Inspecting Output Files
-----------------------

Use pd-inspect Utility
~~~~~~~~~~~~~~~~~~~~~~

Inspect TorchScript .pt files:

.. code-block:: bash

    # Inspect a single file
    pd-inspect output.pt

    # Inspect all files in a tar archive
    pd-inspect archive.tar.gz

    # Inspect multiple files
    pd-inspect output1.pt output2.pt output3.pt

Python API
~~~~~~~~~~

.. code-block:: python

    from snapy.api.pd_inspect import inspect_pt_file

    # Inspect file
    inspect_pt_file("output.pt")

Visualization
-------------

Using Matplotlib
~~~~~~~~~~~~~~~~

Basic 2D visualization:

.. code-block:: python

    from netCDF4 import Dataset
    import matplotlib.pyplot as plt
    import numpy as np

    # Read data
    nc = Dataset("simulation.out1.00001.nc", "r")
    time = nc.variables["time"][:]
    density = nc.variables["rho"][:]
    nc.close()

    # Plot snapshot at last time step
    plt.figure(figsize=(10, 8))
    plt.imshow(density[-1, :, :, 0], origin="lower", aspect="auto")
    plt.colorbar(label="Density (kg/m³)")
    plt.xlabel("x2")
    plt.ylabel("x3")
    plt.title(f"Density at t = {time[-1]:.3f} s")
    plt.savefig("density_snapshot.png", dpi=150)

Time Series Animation
~~~~~~~~~~~~~~~~~~~~~

Create animation of time evolution:

.. code-block:: python

    from netCDF4 import Dataset
    import matplotlib.pyplot as plt
    import matplotlib.animation as animation
    import numpy as np

    # Read data
    nc = Dataset("simulation.out1.nc", "r")
    time = nc.variables["time"][:]
    density = nc.variables["rho"][:]

    # Create figure
    fig, ax = plt.subplots(figsize=(10, 8))

    # Initial frame
    im = ax.imshow(density[0, :, :, 0], origin="lower", aspect="auto",
                   vmin=density.min(), vmax=density.max())
    plt.colorbar(im, ax=ax, label="Density (kg/m³)")
    title = ax.set_title(f"t = {time[0]:.3f} s")

    def update(frame):
        im.set_data(density[frame, :, :, 0])
        title.set_text(f"t = {time[frame]:.3f} s")
        return [im, title]

    anim = animation.FuncAnimation(fig, update, frames=len(time),
                                  interval=50, blit=True)
    anim.save("density_evolution.mp4", fps=20, dpi=150)

    nc.close()

Using ParaView
~~~~~~~~~~~~~~

For 3D visualization, use ParaView:

1. Open NetCDF file in ParaView
2. Select the appropriate reader (NetCDF files generic reader)
3. Apply filters and visualizations as needed

Export formats compatible with ParaView:

.. code-block:: yaml

    output:
      format: netcdf
      variables: [density, velocity, pressure]

Data Analysis
-------------

Time-Averaged Statistics
~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    from netCDF4 import Dataset
    import numpy as np

    nc = Dataset("simulation.out1.nc", "r")
    density = nc.variables["rho"][:]

    # Time-averaged density
    rho_mean = np.mean(density, axis=0)

    # RMS fluctuations
    rho_fluct = density - rho_mean[np.newaxis, :, :, :]
    rho_rms = np.sqrt(np.mean(rho_fluct**2, axis=0))

    nc.close()

Spatial Statistics
~~~~~~~~~~~~~~~~~~

.. code-block:: python

    # Horizontal average
    rho_horz_mean = np.mean(density, axis=(2, 3))

    # Vertical profile
    rho_vert_profile = np.mean(density, axis=(0, 2, 3))

Power Spectra
~~~~~~~~~~~~~

.. code-block:: python

    import numpy as np
    from scipy import fft

    # 2D power spectrum
    rho_2d = density[-1, :, :, 0]

    # FFT
    rho_fft = fft.fft2(rho_2d)
    power = np.abs(rho_fft)**2

    # Radially averaged spectrum
    ny, nx = rho_2d.shape
    ky = fft.fftfreq(ny)
    kx = fft.fftfreq(nx)
    kx, ky = np.meshgrid(kx, ky)
    k = np.sqrt(kx**2 + ky**2)

    # Bin by wavenumber
    k_bins = np.linspace(0, k.max(), 50)
    power_spectrum = np.zeros(len(k_bins) - 1)

    for i in range(len(k_bins) - 1):
        mask = (k >= k_bins[i]) & (k < k_bins[i+1])
        power_spectrum[i] = np.mean(power[mask])

Custom Output Functions
-----------------------

Register custom output:

.. code-block:: python

    import snapy
    import torch

    def custom_output(vars):
        """Return custom derived quantities."""
        # Extract variables
        rho = vars["hydro_w"][snapy.kIDN, :, :, :]
        vel1 = vars["hydro_w"][snapy.kIV1, :, :, :]
        vel2 = vars["hydro_w"][snapy.kIV2, :, :, :]
        vel3 = vars["hydro_w"][snapy.kIV3, :, :, :]
        press = vars["hydro_w"][snapy.kIPR, :, :, :]

        # Compute derived quantities
        ke = 0.5 * rho * (vel1**2 + vel2**2 + vel3**2)
        gamma = 1.4
        ie = press / (gamma - 1.0)
        total_energy = ke + ie

        return {
            "kinetic_energy": ke,
            "internal_energy": ie,
            "total_energy": total_energy,
        }

    # Register callback
    block.set_user_output_func(custom_output)

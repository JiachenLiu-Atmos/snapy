Distributed Simulations
=======================

Snapy supports distributed parallel simulations using UCX on Linux. Gloo
remains the CPU-only and macOS distributed backend.

Distributed Architecture
------------------------

Snapy uses domain decomposition to split the computational domain across multiple processes. Each process owns a subdomain and communicates with neighbors to exchange boundary (halo) data.

Setup
-----

Linux/Unix runtime systems use UCX by default. macOS runtime systems use Gloo by
default. Select a different distributed backend with the ``BACKEND`` environment
variable:

.. code-block:: bash

    export BACKEND=gloo

The YAML ``distribute`` block sets the mesh partition. The solver chooses
the exchange schedule automatically. The ``BACKEND`` environment variable
selects the transport even if the deck contains a ``backend`` entry.

Communication automatically follows each tensor's device type. For CUDA
execution, build with ``-DCUDA=ON`` and set ``DEVICE=cuda`` when launching the
provided examples.

Basic distributed setup using ``torchrun``:

.. code-block:: bash

    # Single node, 4 GPUs
    torchrun --nproc_per_node=4 simulation.py

    # Multi-node (2 nodes, 4 GPUs each)
    torchrun --nnodes=2 --nproc_per_node=4 --node_rank=0 \
             --master_addr="master_node" --master_port=29500 \
             simulation.py

For non-``torchrun`` launchers, set ``MASTER_ADDR``, ``MASTER_PORT``,
``RANK``/``PROCESS_RANK``, and ``WORLD_SIZE``/``PROCESS_WORLD_SIZE`` in every
rank's environment. ``MASTER_PORT`` is required when more than one process
participates; otherwise ranks may try to create or join different rendezvous
stores. Single-process runs may omit ``MASTER_PORT`` and Snapy will choose a
local random port.

Python Code
-----------

Create one ``Mesh`` per process. It advances all local blocks together
and manages the halo buffers, exchanges and waits. For example, this
function advances one step from a fresh initial state. Supply a
problem-specific ``initial_state(block)`` that returns the block's
``hydro_w`` and, for passive tracers, ``scalar_r`` on the chosen device.

.. code-block:: python

    import snapy

    def first_step(filename, initial_state, device):
        options = snapy.MeshOptions.from_yaml(filename)
        mesh = snapy.Mesh(options)
        mesh.to(device)
        states, _ = mesh.initialize([initial_state(b) for b in mesh.blocks])
        mesh.set_cycle(1)
        dt = mesh.max_time_step(states)
        for stage in range(len(mesh.blocks[0].module("intg").stages)):
            mesh.forward(states, dt, stage)
        if mesh.check_redo(states):
            raise RuntimeError("Mesh rejected the first timestep")
        return mesh, states, dt

Domain Layouts
--------------

Set the same ``distribute`` section on every process. The product of
the process count and ``blocks_per_process`` must equal the number of
global mesh blocks. Each of the following examples uses two processes.

Slab Layout
~~~~~~~~~~~

Four blocks split the horizontal plane along x2. Each process owns two
blocks and each block spans the full x1 column.

.. code-block:: yaml

    distribute: {layout: slab, nb2: 4, nb3: 1, blocks_per_process: 2}

Cubed Layout
~~~~~~~~~~~~

Eight blocks split all three axes. Each process owns four blocks.

.. code-block:: yaml

    distribute: {layout: cubed, nb1: 2, nb2: 2, nb3: 2, blocks_per_process: 4}

Cubed Sphere Layout
~~~~~~~~~~~~~~~~~~~

For a cubed sphere, ``nb2`` and ``nb3`` specify the subdivision of each
of the six faces. With one block per face and three blocks per process,
process 0 automatically owns faces 0, 1, 3 and process 1 owns faces
2, 4, 5. This leaves six edges between processes.

.. code-block:: yaml

    distribute: {layout: cubed-sphere, nb2: 1, nb3: 1, blocks_per_process: 3}

Use each block's global rank to find its physical face, including
when initializing fields or assembling distributed output.

.. code-block:: python

    for block in mesh.blocks:
        layout = block.get_layout()
        x2, x3, face = layout.loc_of(layout.options.rank())

Communication Patterns
----------------------

The following examples are for application code with a separately
initialized PyTorch process group. Snapy manages the mesh exchanges
and timestep reductions itself.

Manual Exchange
~~~~~~~~~~~~~~~

For custom communication patterns:

.. code-block:: python

    import torch.distributed as dist

    # Send to neighbor
    if right_rank != -1:
        req_send = dist.isend(send_buffer, right_rank)
        req_recv = dist.irecv(recv_buffer, right_rank)
        req_send.wait()
        req_recv.wait()

Collective Operations
~~~~~~~~~~~~~~~~~~~~~

Use PyTorch's collective operations:

.. code-block:: python

    import torch.distributed as dist

    # All-reduce (sum across all processes)
    total_energy = local_energy.clone()
    dist.all_reduce(total_energy, op=dist.ReduceOp.SUM)

    # Broadcast from rank 0
    if rank == 0:
        config_tensor = torch.tensor([dt, time])
    else:
        config_tensor = torch.zeros(2)
    dist.broadcast(config_tensor, src=0)

Performance Optimization
------------------------

Communication Overlap
~~~~~~~~~~~~~~~~~~~~~

The solver schedules independent work automatically for FP32 and FP64,
including runs without the acoustic filter. Hydro and passive tracers
share a state exchange on all layouts. UCX batches the remote requests
for each block where supported.

On a cubed sphere the solver packs both horizontal face directions,
posts them together and computes the vertical flux while remote
messages travel. For a vertically divided grid the solver can overlap
the vertical flux exchange with horizontal reconstruction. The benefit
depends on the partition, the work per block and the interconnect.

GPU-Direct Communication
~~~~~~~~~~~~~~~~~~~~~~~~

For UCX with GPU-direct support, select CUDA memory and configure the desired
UCX transports for the cluster:

.. code-block:: bash

    export BACKEND=ucx
    export DEVICE=cuda
    export UCX_TLS=rc,cuda_copy,cuda_ipc

Load Balancing
--------------

The domain decomposition should balance work across processes. For uniform grids, equal subdivision works well. For non-uniform grids or adaptive refinement, consider dynamic load balancing.

Slurm Integration
-----------------

Example Slurm script:

.. code-block:: bash

    #!/bin/bash
    #SBATCH --job-name=snapy_sim
    #SBATCH --nodes=4
    #SBATCH --ntasks-per-node=4
    #SBATCH --gpus-per-node=4
    #SBATCH --time=24:00:00

    # Load modules
    module load cuda/12.1
    export BACKEND=ucx
    export DEVICE=cuda

    # Run simulation
    srun torchrun --nnodes=$SLURM_NNODES \
                  --nproc_per_node=4 \
                  --master_addr=$(scontrol show hostname $SLURM_NODELIST | head -n1) \
                  --master_port=29500 \
                  simulation.py --device=cuda --layout=slab --px3=4 --px2=4

Debugging
---------

Debug distributed simulations:

.. code-block:: python

    import torch.distributed as dist

    rank = dist.get_rank()

    # Print from all ranks
    print(f"[Rank {rank}] Initialized successfully")

    # Synchronize all processes
    dist.barrier()

    # Check for NaN values
    if torch.isnan(vars["hydro_w"]).any():
        print(f"[Rank {rank}] NaN detected!")
        dist.barrier()
        raise RuntimeError("NaN detected")

Enable UCX debugging:

.. code-block:: bash

    export UCX_LOG_LEVEL=info

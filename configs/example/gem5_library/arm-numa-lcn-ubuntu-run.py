# Copyright (c) 2026 Hyundai Motor Company. All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are
# met: redistributions of source code must retain the above copyright
# notice, this list of conditions and the following disclaimer;
# redistributions in binary form must reproduce the above copyright
# notice, this list of conditions and the following disclaimer in the
# documentation and/or other materials provided with the distribution;
# neither the name of the copyright holders nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
# A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
# OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
# LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
# DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
# THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT

"""
This script boots Ubuntu on an Arm system of two chips (NUMA nodes), each
with a 2x2 mesh of a CHI interconnect. The meshes are joined in a single
mesh, so the routers of the facing edges of the chips are linked.

Each chip has 4 cores, 2 home nodes (HN-Fs) and 2 memory channels. Every
HN-F is paired with a local coherency node (LCN), as in the HN-S nodes of the
Arm CMN: the LCN caches the data of the other chip, so the cores do not cross
the link between the chips for every access to it. Use ``--no-lcn`` to remove the
LCNs and compare.

The memory is a ``NumaMemory``, one memory per chip. The ``ArmBoard`` tells
the kernel the NUMA node of every CPU and memory range in the device tree. The
simulation boots Ubuntu and runs a script that prints what the kernel knows
about the NUMA nodes, and then checks that the memory of each node can be
used from the cores of the other.

The simulation has two steps that run the same workload:

1. Boot with ATOMIC cores and take a checkpoint, right before the guest
   runs the ``numactl`` commands. With Ruby, ATOMIC cores access the memory
   without the caches (the caches, the LCNs and the interconnect are not
   exercised), so the boot is fast but it only checks that the NUMA system
   is built and that the guest sees it.
2. Restore the checkpoint with O3 cores. The ``numactl`` commands then run
   on detailed cores, and their accesses to the memory of the other chip go
   through the caches, the LCNs and the mesh. The checkpoint does not have
   the state of the caches, so the same checkpoint can be restored with and
   without ``--no-lcn`` to compare.

Usage
-----

```
scons build/ARM/gem5.opt -j<NUM_CPUS>

# 1. Boot with ATOMIC cores and save the checkpoint in m5out/checkpoint
./build/ARM/gem5.opt configs/example/gem5_library/arm-numa-lcn-ubuntu-run.py

# 2. Restore it with O3 cores (the directory is named after the tick)
./build/ARM/gem5.opt -d m5out-o3 \\
    configs/example/gem5_library/arm-numa-lcn-ubuntu-run.py \\
    --cpu-type o3 --restore-checkpoint m5out/checkpoint/cpt.<tick>
```

The NUMA nodes of the guest are in the terminal output of the simulation
(``board.terminal`` in the output directory).
"""

import argparse
from pathlib import Path

from m5 import options
from m5.objects import (
    ArmDefaultRelease,
    VExpress_GEM5_Foundation,
)

from gem5.components.boards.arm_board import ArmBoard
from gem5.components.cachehierarchies.chi.nodes.abstract_node import (
    CHI_NodeType,
    Node_Params,
)
from gem5.components.cachehierarchies.chi.private_l1_private_l2_shared_l3_mesh_cache_hierarchy import (
    PrivateL1PrivateL2SharedL3MeshCacheHierarchy,
)
from gem5.components.cachehierarchies.ruby.topologies.custom_mesh import (
    NoC_Params,
)
from gem5.components.memory.dram_interfaces.ddr4 import DDR4_2400_16x4
from gem5.components.memory.memory import ChanneledMemory
from gem5.components.memory.numa_memory import NumaMemory
from gem5.components.processors.cpu_types import CPUTypes
from gem5.components.processors.simple_processor import SimpleProcessor
from gem5.isas import ISA
from gem5.resources.resource import obtain_resource
from gem5.simulate.exit_event import ExitEvent
from gem5.simulate.exit_event_generators import save_checkpoint_generator
from gem5.simulate.simulator import Simulator

parser = argparse.ArgumentParser(
    description="Boots Ubuntu on two NUMA nodes of a CHI mesh with LCNs."
)
parser.add_argument(
    "--no-lcn",
    action="store_true",
    help="Do not add the local coherency nodes (LCNs).",
)
parser.add_argument(
    "--cpu-type",
    choices=["atomic", "o3"],
    default="atomic",
    help="Type of the cores (default: atomic). Booting with O3 cores takes "
    "too long, so they need --restore-checkpoint.",
)
parser.add_argument(
    "--checkpoint-dir",
    type=Path,
    default=Path(options.outdir) / "checkpoint",
    help="Directory where the checkpoint (cpt.<tick>) is saved "
    "(default: <output directory>/checkpoint).",
)
parser.add_argument(
    "--restore-checkpoint",
    type=Path,
    default=None,
    help="Restore the simulation from this checkpoint (a cpt.<tick> "
    "directory) instead of booting.",
)
args = parser.parse_args()
if args.cpu_type == "o3" and args.restore_checkpoint is None:
    parser.error("--cpu-type o3 needs --restore-checkpoint")

# The global mesh has 4 rows of 2 routers (router id = row * 2 + column).
# NUMA node 0 is the rows 0 and 1, and NUMA node 1 is the rows 2 and 3:
#
#   NUMA node 0:   0 --- 1
#                  |     |
#                  2 --- 3
#                  |     |     <- links between the chips
#   NUMA node 1:   4 --- 5
#                  |     |
#                  6 --- 7
#
# The routers of the edges of the NUMA nodes that face each other are linked
# by the mesh (2-4 and 3-5).
NUM_NUMA_NODES = 2
ROUTERS_PER_NODE = 4
CORES = [router for router in range(NUM_NUMA_NODES * ROUTERS_PER_NODE)]
NUMA_NODE_OF_CORE = [router // ROUTERS_PER_NODE for router in CORES]

# Two HN-S (an HN-F and an LCN) per NUMA node: the routers 1 and 2 of the
# NUMA node 0, and 5 and 6 of the NUMA node 1. The memory of the system is
# interleaved between the HN-Fs of its NUMA node.
HN_ROUTERS = [1, 2, 5, 6]
NUMA_NODE_OF_HN = [0, 0, 1, 1]

# Two memory channels (SNFs) per NUMA node.
SNF_ROUTERS = [0, 3, 4, 7]
NUMA_NODE_OF_SNF = [0, 0, 1, 1]

cache_hierarchy = PrivateL1PrivateL2SharedL3MeshCacheHierarchy(
    l1d_size="32KiB",
    l1d_assoc=4,
    l1i_size="32KiB",
    l1i_assoc=4,
    l2_size="256KiB",
    l2_assoc=8,
    # The size of the L3 and of the LCN is per HN-S
    l3_size="1MiB",
    l3_assoc=16,
    lcn_size="512KiB",
    lcn_assoc=8,
    noc_params=NoC_Params(num_rows=4, num_cols=2),
)

# A core (RNF) per router. The NUMA node of the other nodes is the one of the
# memory they serve.
nodes = [
    Node_Params(
        node_type=CHI_NodeType.CHI_RNF,
        router_list=CORES,
        numa_nodes=NUMA_NODE_OF_CORE,
    ),
    Node_Params(
        node_type=CHI_NodeType.CHI_HNF,
        router_list=HN_ROUTERS,
        numa_nodes=NUMA_NODE_OF_HN,
    ),
    Node_Params(
        node_type=CHI_NodeType.CHI_SNF_MainMem,
        router_list=SNF_ROUTERS,
        numa_nodes=NUMA_NODE_OF_SNF,
    ),
    # The boot memory and the DMA nodes are in the NUMA node 0
    Node_Params(node_type=CHI_NodeType.CHI_SNF_BootMem, router_list=[1]),
    Node_Params(
        node_type=CHI_NodeType.CHI_RNI_DMA,
        router_list=[0],
        num_nodes_per_router=2,
    ),
]
if not args.no_lcn:
    nodes.append(
        Node_Params(
            node_type=CHI_NodeType.CHI_LCN,
            router_list=HN_ROUTERS,
            numa_nodes=NUMA_NODE_OF_HN,
        )
    )
for node in nodes:
    cache_hierarchy.add_nodes(node)

# Memory: 1GiB of DDR4 per NUMA node, with a channel per SNF of the node.
memory = NumaMemory(
    [
        ChanneledMemory(
            dram_interface_class=DDR4_2400_16x4,
            num_channels=NUMA_NODE_OF_SNF.count(numa_node),
            interleaving_size=64,
            size="1GiB",
        )
        for numa_node in range(NUM_NUMA_NODES)
    ]
)

# A core per RNF.
processor = SimpleProcessor(
    cpu_type={"atomic": CPUTypes.ATOMIC, "o3": CPUTypes.O3}[args.cpu_type],
    num_cores=len(CORES),
    isa=ISA.ARM,
    clk_freq="3GHz",
)

board = ArmBoard(
    clk_freq="3GHz",
    processor=processor,
    memory=memory,
    cache_hierarchy=cache_hierarchy,
    release=ArmDefaultRelease(),
    platform=VExpress_GEM5_Foundation(),
)

# The workload boots Ubuntu 24.04 without systemd, and runs the script after
# the boot. The script takes a checkpoint first, so a restored simulation
# continues with the numactl commands.
workload = obtain_resource(
    "arm-ubuntu-24.04-boot-no-systemd", resource_version="2.0.0"
)
workload.set_parameter(
    "readfile_contents",
    "m5 checkpoint;"
    " numactl --hardware;"
    " numactl --cpunodebind=0 --membind=1 true"
    " && echo 'node 0 cores use the memory of node 1: ok';"
    " numactl --cpunodebind=1 --membind=0 true"
    " && echo 'node 1 cores use the memory of node 0: ok'",
)
if args.restore_checkpoint is not None:
    workload.set_parameter("checkpoint", args.restore_checkpoint)
board.set_workload(workload)

simulator = Simulator(
    board=board,
    on_exit_event={
        ExitEvent.CHECKPOINT: save_checkpoint_generator(args.checkpoint_dir)
    },
)
simulator.run()

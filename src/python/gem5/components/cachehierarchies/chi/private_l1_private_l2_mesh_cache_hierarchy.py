# Copyright (c) 2026 Hyundai Motor Company. All rights reserved.
# Copyright (c) 2026 Arm Limited
# All rights reserved.
#
# The license below extends only to copyright in the software and shall
# not be construed as granting a license to any other intellectual
# property including but not limited to intellectual property relating
# to a hardware implementation of the functionality of the software
# licensed hereunder.  You may use the software subject to the license
# terms below provided that you ensure that this notice is replicated
# unmodified and in its entirety in all distributions of the software,
# modified or unmodified, in source code or in binary form.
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
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import math
from dataclasses import dataclass
from typing import (
    List,
    Optional,
    Tuple,
)

from m5.objects import (
    NULL,
    RubyCache,
    RubyPortProxy,
    RubySequencer,
    RubySystem,
)
from m5.objects.SubSystem import SubSystem
from m5.params import AddrRange

from gem5.coherence_protocol import CoherenceProtocol
from gem5.utils.requires import requires

requires(coherence_protocol_required=CoherenceProtocol.CHI)

from gem5.components.boards.abstract_board import AbstractBoard
from gem5.components.cachehierarchies.abstract_cache_hierarchy import (
    AbstractCacheHierarchy,
)
from gem5.components.cachehierarchies.abstract_two_level_cache_hierarchy import (
    AbstractTwoLevelCacheHierarchy,
)
from gem5.components.cachehierarchies.ruby.abstract_ruby_cache_hierarchy import (
    AbstractRubyCacheHierarchy,
)
from gem5.components.cachehierarchies.ruby.topologies.custom_mesh import (
    CustomMesh,
    GarnetCustomMesh,
)
from gem5.components.cachehierarchies.ruby.topologies.custom_mesh import (
    NoC_Params as CustomMeshNoC_Params,
)
from gem5.components.processors.abstract_core import AbstractCore
from gem5.isas import ISA
from gem5.utils.override import overrides

from .nodes.abstract_node import (
    CHI_NodeType,
    Node_Params,
)
from .nodes.directory import (
    BaseDirectory,
    SimpleDirectory,
)
from .nodes.dma_requestor import DMARequestor
from .nodes.hnf import (
    CHI_HNF,
)
from .nodes.l1_cache import L1CacheController
from .nodes.l2_cache import L2CacheController
from .nodes.lcn import (
    CHI_LCN,
    CHI_LCNController,
)
from .nodes.memory_controller import MemoryController
from .nodes.rnf import (
    CHI_RNF,
    CHI_RNI_DMA,
)
from .nodes.snf import (
    CHI_SNF_BootMem,
    CHI_SNF_MainMem,
)


@dataclass
class _NumaLayout:
    """The NUMA node of every CHI node, and the memory ranges of every
    NUMA node. See PrivateL1PrivateL2MeshCacheHierarchy for the rules."""

    num_nodes: int
    # memory_ranges[n] is the list of ranges of the main memory of NUMA node n
    memory_ranges: list[list[AddrRange]]
    # node_ranges[n] is the list of ranges owned by NUMA node n: the main
    # memory, plus other memories (e.g., the boot memory) for NUMA node 0
    node_ranges: list[list[AddrRange]]
    # The NUMA node of the i-th node of each type
    rnf: list[int]
    hnf: list[int]
    snf: list[int]
    rni: list[int]
    lcn: list[int]


class PrivateL1PrivateL2MeshCacheHierarchy(
    AbstractRubyCacheHierarchy, AbstractTwoLevelCacheHierarchy
):
    """A CHI private L1/private L2 hierarchy wired with a configurable mesh.

    **NUMA support**

    The nodes can be split in multiple NUMA nodes by setting
    ``Node_Params.numa_nodes`` for the RNF, HNF and SNF_MainMem nodes (and
    optionally for the RNI_DMA nodes, which default to NUMA node 0).

    * The memory ranges of the NUMA nodes are the ones of the memory of the
      board, when it is split in NUMA nodes (``NumaMemory``). Otherwise, they
      are the first ``N`` ranges returned by ``board.get_mem_ranges()``, i.e.,
      range ``n`` is owned by NUMA node ``n``. Any further range (e.g., the
      boot memory) is owned by NUMA node 0.
    * Every NUMA node has its own HNFs (interleaved over the ranges of the
      node with the address hash of the NoC parameters, ``hnf_hash``) and
      SNFs.
    * When there is more than one NUMA node, local coherency nodes (LCN,
      ``CHI_NodeType.CHI_LCN``) can be added. Without LCNs, the request nodes
      access the HNFs of the remote NUMA nodes directly. With LCNs, the LCNs
      and the HNFs of the NUMA node are the downstream of the request nodes
      of the NUMA node. The LCNs own the ranges of all the *remote* NUMA
      nodes: they cache remote data and filter snoops to remote nodes.
      See ``CHI_LCNController``. A NUMA node has either:

      - a single LCN that owns all the remote ranges, or
      - one LCN per HNF. The LCNs are sliced like the HNFs, so the i-th LCN of
        a NUMA node owns the remote addresses that the i-th HNF of the NUMA
        node would own if they were local, i.e., the HNF and the LCN with the
        same index form a HN-S. Place both in the same router in the
        topology config to model it. ``lcn_size`` is the size of each LCN.
    """

    def __init__(
        self,
        l1i_size: str,
        l1i_assoc: int,
        l1d_size: str,
        l1d_assoc: int,
        l2_size: str,
        l2_assoc: int,
        noc_params: CustomMeshNoC_Params,
        lcn_size: str = "4MiB",
        lcn_assoc: int = 16,
    ):
        """
        :param lcn_size: The size of the cache of each local coherency node.
                         Only used when the nodes are split in NUMA nodes.
        :param lcn_assoc: The associativity of the LCN cache.
        """
        AbstractRubyCacheHierarchy.__init__(self=self)
        AbstractTwoLevelCacheHierarchy.__init__(
            self,
            l1i_size=l1i_size,
            l1i_assoc=l1i_assoc,
            l1d_size=l1d_size,
            l1d_assoc=l1d_assoc,
            l2_size=l2_size,
            l2_assoc=l2_assoc,
        )

        self._noc_params = noc_params
        self._node_params: dict[CHI_NodeType, Node_Params] = {}
        self._lcn_size = lcn_size
        self._lcn_assoc = lcn_assoc
        self._numa: _NumaLayout | None = None

    def add_nodes(self, node_params: Node_Params):
        self._node_params[node_params.node_type] = node_params

    def _get_node_params(self, node_type: CHI_NodeType) -> Node_Params | None:
        mandatory_node_types = (
            CHI_NodeType.CHI_RNF,
            CHI_NodeType.CHI_HNF,
            CHI_NodeType.CHI_SNF_MainMem,
        )

        node_params = self._node_params.get(node_type)
        if node_params is None and node_type in mandatory_node_types:
            raise ValueError(
                f"Node parameters for {node_type.name} must be provided via add_nodes()."
            )
        return node_params

    @overrides(AbstractCacheHierarchy)
    def get_coherence_protocol(self):
        return CoherenceProtocol.CHI

    @staticmethod
    def _get_network_clock_period(board: AbstractBoard) -> float:
        """Period in seconds of the clock of the network (the board clock)."""
        clock = board.get_clock_domain().clock
        if isinstance(clock, (list, tuple)) or hasattr(clock, "__getitem__"):
            clock = clock[0]
        return float(clock.period.value)

    @overrides(AbstractCacheHierarchy)
    def incorporate_cache(self, board: AbstractBoard) -> None:
        super().incorporate_cache(board)
        self.ruby_system = RubySystem()

        # Ruby's global network.
        use_garnet = self._noc_params.garnet is not None
        self.ruby_system.network = (
            GarnetCustomMesh if use_garnet else CustomMesh
        )(
            ruby_system=self.ruby_system,
            noc_params=self._noc_params,
            clock_period=self._get_network_clock_period(board),
        )

        if not use_garnet:
            # The channels of the SimpleNetwork. Garnet has a link per channel
            # (see Garnet_Params.per_vnet_links)
            self.ruby_system.network.physical_vnets_channels = [
                self._noc_params.req_int_channels,
                self._noc_params.snp_int_channels,
                self._noc_params.rsp_int_channels,
                self._noc_params.dat_int_channels,
            ]

            self.ruby_system.network.physical_vnets_bandwidth = [
                self._noc_params.cntrl_msg_size,
                self._noc_params.cntrl_msg_size,
                self._noc_params.cntrl_msg_size,
                self._noc_params.cntrl_msg_size + self._noc_params.data_width,
            ]

        # Network configurations
        # virtual networks: 0=request, 1=snoop, 2=response, 3=data
        self.ruby_system.number_of_virtual_networks = 4
        self.ruby_system.network.number_of_virtual_networks = 4
        self.ruby_system.network.control_msg_size = (
            self._noc_params.cntrl_msg_size
        )
        self.ruby_system.network.data_msg_size = self._noc_params.data_width

        rnf_params = self._get_node_params(CHI_NodeType.CHI_RNF)
        hnf_params = self._get_node_params(CHI_NodeType.CHI_HNF)
        snf_params = self._get_node_params(CHI_NodeType.CHI_SNF_MainMem)
        snf_boot_params = self._get_node_params(CHI_NodeType.CHI_SNF_BootMem)
        rni_params = self._get_node_params(CHI_NodeType.CHI_RNI_DMA)
        lcn_params = self._get_node_params(CHI_NodeType.CHI_LCN)

        self._numa = self._create_numa_layout(
            board,
            rnf_params,
            hnf_params,
            snf_params,
            rni_params,
            lcn_params,
        )

        num_hnfs = hnf_params.num_nodes()
        num_rnfs = rnf_params.num_nodes()
        num_snfs = snf_params.num_nodes()
        num_boot_snfs = (
            snf_boot_params.num_nodes() if snf_boot_params is not None else 0
        )
        num_rnis = rni_params.num_nodes() if rni_params is not None else 0

        if num_hnfs < 1:
            raise ValueError("Number of HNFs must be at least 1.")

        cores = list(board.get_processor().get_cores())

        # This is where we start instantiating CHI nodes
        # The logic might appear weird, because of how
        # we first generate a list and then we assign
        # it to a member variable immediately after.
        # This is because we need to allow for the following
        # gem5 constraints
        #
        # 1) A SimObject cannot have empty list as a child
        # (unless it is a Param), therefore we cannot do
        # direct assignment for optional nodes like for example
        # self.rni_nodes = self._create_dma_controllers(..)
        #
        # 2) If we do the member assignment at the end, all
        # CHI nodes names will be wrong. This is because
        # the first assignment specifies the name. However
        # as we are creating and connecting nodes at the same
        # time, doing something like
        #
        # rnf.setDownstreamNodes(self._hnf_nodes)
        #
        # will name all hnf nodes as rnf.upstream_destination
        # Therefore by immediately doing self.hnf_nodes = hnf_nodes
        # We make sure they are properly named as "hnf_nodes"

        # Create the coherent side of the memory controllers
        snf_nodes, snf_boot_nodes = self._create_snfs(
            board, num_snfs, num_boot_snfs
        )
        self.snf_nodes = snf_nodes
        if num_boot_snfs > 0:
            self.snf_boot_nodes = snf_boot_nodes

        hnf_nodes = self._create_hnfs(board, num_hnfs)
        self.hnf_nodes = hnf_nodes

        # The LCNs have the HNFs of the other NUMA nodes as downstream
        lcn_nodes = []
        if lcn_params is not None:
            lcn_nodes = self._create_lcns(board)
            self.lcn_nodes = lcn_nodes

        # Create one core cluster with a split I/D cache for each core
        rnf_nodes = self._create_rnfs(board, cores, num_rnfs)
        self.rnf_nodes = rnf_nodes

        # Create the DMA Controllers, if required.
        rni_nodes = self._create_dma_controllers(board, num_rnis)
        if num_rnis > 0:
            self.rni_nodes = rni_nodes

        self.ruby_system.num_of_sequencers = len(self.rnf_nodes) * 2 + len(
            rni_nodes
        )

        self.ruby_system.network.connectControllers(
            rnf=(rnf_nodes, rnf_params),
            hnf=(hnf_nodes, hnf_params),
            snf=(snf_nodes, snf_params),
            snf_boot=(snf_boot_nodes, snf_boot_params),
            rni=(rni_nodes, rni_params),
            lcn=(lcn_nodes, lcn_params),
        )

        self._configure_controllers(
            (rnf_nodes, rnf_params),
            (hnf_nodes, hnf_params),
            (snf_nodes, snf_params),
            (snf_boot_nodes, snf_boot_params),
            (rni_nodes, rni_params),
            (lcn_nodes, lcn_params),
        )

        if not use_garnet:
            self.ruby_system.network.setup_buffers()

        # Set up a proxy port for the system_port. Used for load binaries and
        # other functional-only things.
        self.ruby_system.sys_port_proxy = RubyPortProxy(
            ruby_system=self.ruby_system
        )
        board.connect_system_port(self.ruby_system.sys_port_proxy.in_ports)

    def _configure_controllers(
        self, *node_groups: tuple[list[SubSystem], Node_Params | None]
    ) -> None:
        req_channels = self._noc_params.req_ext_channels
        snp_channels = self._noc_params.snp_ext_channels
        rsp_channels = self._noc_params.rsp_ext_channels
        dat_channels = self._noc_params.dat_ext_channels

        for node_list, node_params in node_groups:
            if node_params is None:
                continue

            # Keep aligned with CustomMesh.distribute_nodes latency handling.
            inbound_latency = (
                node_params.inbound_link_latency
                if node_params.inbound_link_latency
                else self._noc_params.node_link_latency
            )
            outbound_latency = (
                node_params.outbound_link_latency
                if node_params.outbound_link_latency
                else self._noc_params.node_link_latency
            )

            for node in node_list:
                for ctrl in node.getNetworkSideControllers():
                    # Enforces the number of channels or ports between
                    # the node and the router by limiting the number of
                    # messages that can be consumed in a cycle
                    ctrl.reqIn.max_dequeue_rate = req_channels
                    ctrl.snpIn.max_dequeue_rate = snp_channels
                    ctrl.rspIn.max_dequeue_rate = rsp_channels
                    ctrl.datIn.max_dequeue_rate = dat_channels
                    ctrl.reqOut.max_dequeue_rate = req_channels
                    ctrl.snpOut.max_dequeue_rate = snp_channels
                    ctrl.rspOut.max_dequeue_rate = rsp_channels
                    ctrl.datOut.max_dequeue_rate = dat_channels

                    # Fine tuned the buffers size to properly create contention
                    # and network stalls.  Sizes are set similarly to
                    # src/mem/ruby/network/simple/SimpleLink.py
                    ctrl.reqIn.buffer_size = req_channels * (
                        inbound_latency + 1
                    )
                    ctrl.snpIn.buffer_size = snp_channels * (
                        inbound_latency + 1
                    )
                    ctrl.rspIn.buffer_size = rsp_channels * (
                        inbound_latency + 1
                    )
                    ctrl.datIn.buffer_size = dat_channels * (
                        inbound_latency + 1
                    )
                    ctrl.reqOut.buffer_size = req_channels * (
                        outbound_latency + 1
                    )
                    ctrl.snpOut.buffer_size = snp_channels * (
                        outbound_latency + 1
                    )
                    ctrl.rspOut.buffer_size = rsp_channels * (
                        outbound_latency + 1
                    )
                    ctrl.datOut.buffer_size = dat_channels * (
                        outbound_latency + 1
                    )

                    # The latency for outbound messages to the network is defined by
                    # these parameters when enqueueing messages in the SLICC code
                    ctrl.request_latency = outbound_latency
                    ctrl.response_latency = outbound_latency
                    ctrl.snoop_latency = outbound_latency
                    ctrl.data_latency = outbound_latency

    def _create_numa_layout(
        self,
        board: AbstractBoard,
        rnf_params: Node_Params,
        hnf_params: Node_Params,
        snf_params: Node_Params,
        rni_params: Node_Params | None,
        lcn_params: Node_Params | None,
    ) -> _NumaLayout | None:
        """Validate the NUMA configuration of the nodes, if any.

        :returns: The NUMA layout or None if the nodes are not split in
                  NUMA nodes.
        """
        mandatory = (rnf_params, hnf_params, snf_params)
        if lcn_params is None and not any(
            p.numa_nodes is not None for p in mandatory
        ):
            return None

        if any(p.numa_nodes is None for p in mandatory):
            raise ValueError(
                "To define NUMA nodes, Node_Params.numa_nodes must be set "
                "for the RNF, HNF and SNF_MainMem nodes."
            )

        optional = (rni_params, lcn_params)
        for params in mandatory + tuple(p for p in optional if p):
            if params.numa_nodes is None:
                continue
            if len(params.numa_nodes) != params.num_nodes():
                raise ValueError(
                    f"{params.node_type.name}: numa_nodes must have one "
                    f"entry per node ({len(params.numa_nodes)} entries for "
                    f"{params.num_nodes()} nodes)."
                )

        num_numa_nodes = (
            max(max(int(n) for n in p.numa_nodes) for p in mandatory) + 1
        )
        for params in mandatory + tuple(p for p in optional if p):
            if params.numa_nodes is None:
                continue
            if any(
                not 0 <= int(n) < num_numa_nodes for n in params.numa_nodes
            ):
                raise ValueError(
                    f"{params.node_type.name}: NUMA node ids must be in "
                    f"[0, {num_numa_nodes})."
                )

        for numa_node in range(num_numa_nodes):
            for params in (hnf_params, snf_params):
                count = [int(n) for n in params.numa_nodes].count(numa_node)
                if count < 1:
                    raise ValueError(
                        f"NUMA node {numa_node} has no "
                        f"{params.node_type.name} node."
                    )

        if lcn_params is not None and lcn_params.numa_nodes is None:
            raise ValueError("Node_Params.numa_nodes must be set for CHI_LCN.")
        if num_numa_nodes > 1 and lcn_params is not None:
            # A NUMA node has either a single LCN, or one LCN per HNF (the
            # LCNs are sliced like the HNFs, i.e., the HNFs and the LCNs are
            # HN-S nodes)
            lcn_numa_nodes = [int(n) for n in lcn_params.numa_nodes]
            hnf_numa_nodes = [int(n) for n in hnf_params.numa_nodes]
            for numa_node in range(num_numa_nodes):
                num_lcns = lcn_numa_nodes.count(numa_node)
                num_hnfs = hnf_numa_nodes.count(numa_node)
                if num_lcns not in (1, num_hnfs):
                    raise ValueError(
                        f"NUMA node {numa_node} has {num_lcns} CHI_LCN nodes. "
                        "It must have either a single one or one per HNF "
                        f"({num_hnfs})."
                    )
        elif lcn_params is not None:
            raise ValueError(
                "CHI_LCN nodes are only valid with more than one NUMA node."
            )

        mem_ranges = list(board.get_mem_ranges())
        memory_ranges = self._get_numa_memory_ranges(
            board, mem_ranges, num_numa_nodes
        )
        node_ranges = [list(ranges) for ranges in memory_ranges]
        # Other memories (e.g., boot memory) belong to NUMA node 0
        known = {(int(r.start), r.size()) for rs in memory_ranges for r in rs}
        node_ranges[0].extend(
            r for r in mem_ranges if (int(r.start), r.size()) not in known
        )

        def numa_nodes_of(params, default=0):
            if params is None:
                return []
            if params.numa_nodes is None:
                return [default] * params.num_nodes()
            return [int(n) for n in params.numa_nodes]

        return _NumaLayout(
            num_nodes=num_numa_nodes,
            memory_ranges=memory_ranges,
            node_ranges=node_ranges,
            rnf=numa_nodes_of(rnf_params),
            hnf=numa_nodes_of(hnf_params),
            snf=numa_nodes_of(snf_params),
            rni=numa_nodes_of(rni_params),
            lcn=numa_nodes_of(lcn_params),
        )

    @staticmethod
    def _get_numa_memory_ranges(
        board: AbstractBoard, mem_ranges: list[AddrRange], num_numa_nodes: int
    ) -> list[list[AddrRange]]:
        """The ranges of the main memory of every NUMA node.

        They are the ones of the memory of the board when it is split in NUMA
        nodes (see ``NumaMemory``). Otherwise, the memory range ``n`` of the
        board belongs to NUMA node ``n``, and the other ranges (e.g., boot
        memory) are not part of the main memory of any NUMA node.
        """
        get_memory = getattr(board, "get_memory", None)
        memory_ranges = (
            get_memory().get_numa_node_ranges() if get_memory else None
        )
        if memory_ranges is not None:
            if len(memory_ranges) != num_numa_nodes:
                raise ValueError(
                    f"The memory of the board has {len(memory_ranges)} NUMA "
                    f"nodes, but the CHI nodes are split in {num_numa_nodes}."
                )
            return [list(ranges) for ranges in memory_ranges]

        if len(mem_ranges) < num_numa_nodes:
            raise ValueError(
                f"{num_numa_nodes} NUMA nodes require at least "
                f"{num_numa_nodes} memory ranges, but the board has "
                f"{len(mem_ranges)}."
            )
        return [[r] for r in mem_ranges[:num_numa_nodes]]

    def _get_hnf_addr_ranges(
        self, board: AbstractBoard, num_hnfs: int
    ) -> list[tuple[list[AddrRange], int]]:
        """Address ranges of every HNF and the number of HNFs they are
        interleaved with.

        Without NUMA nodes all the HNFs are interleaved over all the memory
        ranges. With NUMA nodes, the HNFs of a NUMA node are interleaved over
        the memory ranges of that NUMA node only.
        """
        line_size = board.get_cache_line_size()
        if self._numa is None:
            mem_ranges = list(board.get_mem_ranges())
            return [
                (
                    BaseDirectory.create_addr_ranges(
                        num_directories=num_hnfs,
                        dir_idx=idx,
                        mem_ranges=mem_ranges,
                        cache_line_size=line_size,
                        hashing_class=self._noc_params.hnf_hash,
                    ),
                    num_hnfs,
                )
                for idx in range(num_hnfs)
            ]

        hnf_ranges = []
        for numa_node in self._numa.hnf:
            num_in_node = self._numa.hnf.count(numa_node)
            # Index among the HNFs of the same NUMA node
            idx_in_node = len(
                [
                    n
                    for n in self._numa.hnf[: len(hnf_ranges)]
                    if n == numa_node
                ]
            )
            hnf_ranges.append(
                (
                    BaseDirectory.create_addr_ranges(
                        num_directories=num_in_node,
                        dir_idx=idx_in_node,
                        mem_ranges=self._numa.node_ranges[numa_node],
                        cache_line_size=line_size,
                        hashing_class=self._noc_params.hnf_hash,
                    ),
                    num_in_node,
                )
            )
        return hnf_ranges

    def _get_hnf_downstream_nodes(self, hnf_idx: int) -> list:
        """The SNFs that serve the memory of the given HNF."""
        snf_nodes = self.snf_nodes
        boot_nodes = getattr(self, "snf_boot_nodes", [])
        if self._numa is None:
            return snf_nodes + boot_nodes

        numa_node = self._numa.hnf[hnf_idx]
        nodes = [
            snf
            for snf, snf_numa_node in zip(snf_nodes, self._numa.snf)
            if snf_numa_node == numa_node
        ]
        # Boot memory belongs to NUMA node 0
        return nodes + (boot_nodes if numa_node == 0 else [])

    def _get_local_downstream_nodes(
        self, numa_node: int | None, hnf_nodes: list
    ) -> list:
        """Downstream of a request node: the HNFs and the LCN of its NUMA
        node. Without NUMA nodes, this is all the HNFs."""
        if (
            self._numa is None
            or numa_node is None
            or not getattr(self, "lcn_nodes", [])
        ):
            return hnf_nodes
        local_hnfs = [
            hnf
            for hnf, hnf_numa_node in zip(hnf_nodes, self._numa.hnf)
            if hnf_numa_node == numa_node
        ]
        local_lcns = [
            lcn
            for lcn, lcn_numa_node in zip(
                getattr(self, "lcn_nodes", []), self._numa.lcn
            )
            if lcn_numa_node == numa_node
        ]
        return local_hnfs + local_lcns

    def _create_lcns(self, board: AbstractBoard) -> list[CHI_LCN]:
        """Create the LCNs of every NUMA node.

        The LCNs of a NUMA node share the memory ranges of all the other NUMA
        nodes, interleaved in the same way as the HNFs of the NUMA node when
        there is one LCN per HNF. All of them have the HNFs of the other NUMA
        nodes as downstream.
        """
        if self._numa is None:
            raise ValueError("CHI_LCN nodes require NUMA nodes.")

        line_size = board.get_cache_line_size()
        block_size_bits = int(math.log(line_size, 2))
        lcns = []
        for lcn_idx, lcn_numa_node in enumerate(self._numa.lcn):
            remote_ranges = [
                r
                for numa_node, ranges in enumerate(self._numa.node_ranges)
                if numa_node != lcn_numa_node
                for r in ranges
            ]
            # Index among the LCNs of the same NUMA node
            num_in_node = self._numa.lcn.count(lcn_numa_node)
            idx_in_node = self._numa.lcn[:lcn_idx].count(lcn_numa_node)
            remote_ranges = BaseDirectory.create_addr_ranges(
                num_directories=num_in_node,
                dir_idx=idx_in_node,
                mem_ranges=remote_ranges,
                cache_line_size=line_size,
                hashing_class=self._noc_params.hnf_hash,
            )
            cache = RubyCache(
                size=self._lcn_size,
                assoc=self._lcn_assoc,
                dataAccessLatency=10,
                tagAccessLatency=2,
                # Skip the interleaving bits
                start_index_bit=block_size_bits
                + int(math.log(num_in_node, 2)),
            )
            controller = CHI_LCNController(
                network=self.ruby_system.network,
                cache_line_size=line_size,
                clk_domain=board.get_clock_domain(),
                cache=cache,
                addr_ranges=remote_ranges,
            )
            controller.ruby_system = self.ruby_system

            lcn = CHI_LCN(self.ruby_system, controller)
            lcn.setDownstreamNodes(
                [
                    hnf
                    for hnf, hnf_numa_node in zip(
                        self.hnf_nodes, self._numa.hnf
                    )
                    if hnf_numa_node != lcn_numa_node
                ]
            )
            lcns.append(lcn)

        return lcns

    def _create_hnfs(
        self, board: AbstractBoard, num_hnfs: int
    ) -> list[CHI_HNF]:
        hnfs = []
        for idx, (ranges, _) in enumerate(
            self._get_hnf_addr_ranges(board, num_hnfs)
        ):
            directory = SimpleDirectory(
                self.ruby_system.network,
                cache_line_size=board.get_cache_line_size(),
                clk_domain=board.get_clock_domain(),
                addr_ranges=ranges,
            )
            directory.ruby_system = self.ruby_system

            hnf = CHI_HNF(self.ruby_system, directory)
            hnf.setDownstreamNodes(self._get_hnf_downstream_nodes(idx))

            hnfs.append(hnf)

        return hnfs

    def _create_rnfs(
        self,
        board: AbstractBoard,
        cores: list[AbstractCore],
        num_rnfs: int,
    ) -> list[CHI_RNF]:
        """Given the core and core number, create a split I/D + private L2."""
        rnfs = []
        for core_num, core in enumerate(cores):
            dcache = L1CacheController(
                size=self._l1d_size,
                assoc=self._l1d_assoc,
                network=self.ruby_system.network,
                requires_send_evicts=core.requires_send_evicts(),
                cache_line_size=board.get_cache_line_size(),
                target_isa=board.get_processor().get_isa(),
                clk_domain=board.get_processor().get_clock_domain(),
            )
            dcache.sc_lock_enabled = True
            icache = L1CacheController(
                size=self._l1i_size,
                assoc=self._l1i_assoc,
                network=self.ruby_system.network,
                requires_send_evicts=core.requires_send_evicts(),
                cache_line_size=board.get_cache_line_size(),
                target_isa=board.get_processor().get_isa(),
                clk_domain=board.get_processor().get_clock_domain(),
            )

            icache.sequencer = RubySequencer(
                version=core_num,
                dcache=NULL,
                clk_domain=icache.clk_domain,
                ruby_system=self.ruby_system,
            )
            dcache.sequencer = RubySequencer(
                version=core_num,
                dcache=dcache.cache,
                clk_domain=dcache.clk_domain,
                ruby_system=self.ruby_system,
            )

            l2 = L2CacheController(
                size=self._l2_size,
                assoc=self._l2_assoc,
                network=self.ruby_system.network,
                cache_line_size=board.get_cache_line_size(),
                clk_domain=board.get_processor().get_clock_domain(),
            )

            rnf = CHI_RNF(self.ruby_system, [dcache, icache, l2])

            if board.has_io_bus():
                dcache.sequencer.connectIOPorts(board.get_io_bus())

            dcache.ruby_system = self.ruby_system
            icache.ruby_system = self.ruby_system
            l2.ruby_system = self.ruby_system

            core.connect_icache(icache.sequencer.in_ports)
            core.connect_dcache(dcache.sequencer.in_ports)

            core.connect_walker_ports(
                dcache.sequencer.in_ports,
                icache.sequencer.in_ports,
            )

            # Connect the interrupt ports
            core.connect_interrupt()

            dcache.downstream_destinations = [l2]
            icache.downstream_destinations = [l2]

            numa_node = None
            if self._numa is not None:
                numa_node = self._numa.rnf[core_num]
                core.set_numa_node_id(numa_node)
            rnf.setDownstreamNodes(
                self._get_local_downstream_nodes(numa_node, self.hnf_nodes)
            )

            rnfs.append(rnf)

        return rnfs

    def _order_mem_ports_by_numa_node(
        self, mem_ports: list, num_snfs: int
    ) -> list:
        """Order the memory ports so that the i-th SNF gets a port of its own
        NUMA node. The ports that are not in the main memory ranges of any
        NUMA node (e.g., boot memory) are placed last."""

        def starts_of(rng):
            # A memory spread over several ranges is interleaved over all of
            # them with a sparse range
            return [int(r.start) for r in getattr(rng, "ranges", [rng])]

        def in_ranges(rng, mem_ranges):
            return all(
                any(
                    int(r.start) <= start < int(r.start) + r.size()
                    for r in mem_ranges
                )
                for start in starts_of(rng)
            )

        main_ranges = self._numa.memory_ranges
        ports_per_node = [[] for _ in main_ranges]
        other_ports = []
        for rng, port in mem_ports:
            for numa_node, node_ranges in enumerate(main_ranges):
                if in_ranges(rng, node_ranges):
                    ports_per_node[numa_node].append((rng, port))
                    break
            else:
                other_ports.append((rng, port))

        for numa_node, ports in enumerate(ports_per_node):
            expected = self._numa.snf.count(numa_node)
            if len(ports) != expected:
                raise ValueError(
                    f"NUMA node {numa_node} has {expected} SNF nodes but "
                    f"{len(ports)} memory ports in its memory ranges "
                    f"{main_ranges[numa_node]}."
                )

        ordered = [
            ports_per_node[numa_node].pop(0) for numa_node in self._numa.snf
        ]
        return ordered + other_ports

    def _create_snfs(
        self,
        board: AbstractBoard,
        num_snfs: int,
        num_boot_snfs: int,
    ) -> tuple[list[CHI_SNF_MainMem], list[CHI_SNF_BootMem]]:

        mem_ports = board.get_mem_ports()

        if num_snfs + num_boot_snfs != len(mem_ports):
            raise ValueError(
                f"Defining {num_snfs + num_boot_snfs} CHI_SNF nodes with "
                f"{len(mem_ports)} memory ports."
            )

        if self._numa is not None:
            mem_ports = self._order_mem_ports_by_numa_node(mem_ports, num_snfs)

        snfs_main = []
        snfs_boots = []
        for idx, (rng, port) in enumerate(mem_ports):
            mc = MemoryController(self.ruby_system.network, [rng], port)
            mc.ruby_system = self.ruby_system
            # Clear hack, assuming bootmem ranges are appended at the end
            # of normal memory ranges
            if idx < num_snfs:
                snf = CHI_SNF_MainMem(self.ruby_system, mc)
                snfs_main.append(snf)
            else:
                snf = CHI_SNF_BootMem(self.ruby_system, mc)
                snfs_boots.append(snf)

        return snfs_main, snfs_boots

    def _create_dma_controllers(
        self,
        board: AbstractBoard,
        num_rnis: int,
    ) -> list[CHI_RNI_DMA]:
        rnis = []

        dma_ports = board.get_dma_ports()
        if num_rnis != len(dma_ports):
            raise ValueError(
                f"Defining {num_rnis} CHI_RNI nodes with "
                f"{len(dma_ports)} dma ports."
            )

        for i, port in enumerate(dma_ports):
            ctrl = DMARequestor(
                self.ruby_system.network,
                board.get_cache_line_size(),
                board.get_clock_domain(),
            )
            ctrl.ruby_system = self.ruby_system

            version = len(board.get_processor().get_cores()) + i
            ctrl.sequencer = RubySequencer(
                version=version,
                dcache=NULL,
                in_ports=port,
                ruby_system=self.ruby_system,
            )

            rni = CHI_RNI_DMA(self.ruby_system, ctrl)
            rni.setDownstreamNodes(
                self._get_local_downstream_nodes(
                    self._numa.rni[i] if self._numa is not None else None,
                    self.hnf_nodes,
                )
            )

            rnis.append(rni)

        return rnis

    @overrides(AbstractRubyCacheHierarchy)
    def _reset_version_numbers(self):
        from .nodes.abstract_node import CacheController

        CacheController._version = 0
        MemoryController._version = 0

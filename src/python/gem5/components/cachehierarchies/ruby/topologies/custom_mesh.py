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

import importlib
import importlib.machinery
import importlib.util
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import (
    Any,
    Optional,
    Tuple,
)

from m5.objects import (
    GarnetExtLink,
    GarnetIntLink,
    GarnetNetwork,
    GarnetNetworkInterface,
    GarnetRouter,
    NetworkBridge,
    SimpleExtLink,
    SimpleIntLink,
    SimpleNetwork,
    SrcClockDomain,
    Switch,
    VoltageDomain,
)
from m5.util import (
    fatal,
    warn,
)
from m5.util.convert import toFrequency
from m5.util.custom_mesh_dot_writer import generate_dot

from ...address_hash import (
    AddressHash,
    ConsecutiveAddressHash,
)
from ...chi.noc import NoC_Params as CHI_NoC_Params
from ...chi.nodes.abstract_node import (
    CHI_NodeType,
    Node_Params,
)


def load_topology_config(topology_path: str):
    """Load a topology config Python file as a module."""

    path = Path(topology_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"Topology config does not exist: {topology_path}"
        )

    module_name = f"topology_config_{path.stem}"
    loader = importlib.machinery.SourceFileLoader(module_name, str(path))
    module = importlib.util.module_from_spec(
        importlib.util.spec_from_loader(module_name, loader)
    )
    loader.exec_module(module)
    return module


@dataclass
class Garnet_Params:
    """
    Parameters of the Garnet network (see NoC_Params.garnet).

    :param flit_size: width in bytes of the routers and of the links between
        them. A link carries one flit per cycle. None uses the width of a
        whole data message (NoC_Params.cntrl_msg_size +
        NoC_Params.data_width), like the Arm CMN, where the control fields of
        a channel have their own wires next to the payload: every message is
        a single flit and every channel moves a message per cycle, as in the
        SimpleNetwork.
    :param vcs_per_vnet: virtual channels per virtual network (CHI channel).
    :param per_vnet_links: create one link per CHI channel (req, snp, rsp,
        dat) between connected routers, like the separate physical channels
        of the Arm CMN. Otherwise all channels share one link per direction.
        The chip-to-chip links are always shared (see C2C_Link_Params).
    :param per_vnet_node_links: if per_vnet_links is set, also create one
        link per CHI channel between a node and its router. Otherwise a node
        has a single link to its router for all the channels, which then
        limits the node to one flit per cycle in each direction.
    :param deadlock_threshold: cycles without progress after which Garnet
        reports a deadlock.
    """

    flit_size: int | None = None
    vcs_per_vnet: int = 4
    per_vnet_links: bool = True
    per_vnet_node_links: bool = True
    deadlock_threshold: int = 50000


@dataclass(kw_only=True)
class NoC_Params(CHI_NoC_Params):
    """NoC defaults specialized for the stdlib CustomMesh topology."""

    num_rows: int = 0
    num_cols: int = 0
    pairing: Sequence[Any] | None = None
    hnf_hash: type[AddressHash] = ConsecutiveAddressHash
    # Use the Garnet network, configured by these parameters, instead of the
    # (default) SimpleNetwork
    garnet: Garnet_Params | None = None


class _CustomMeshBuilder:
    """
    Builds the routers and links of a custom mesh. It is shared by the
    networks (CustomMesh, GarnetCustomMesh), which provide the router and link
    objects with the _make_* and _add_* methods.
    """

    def _init_mesh(
        self,
        ruby_system,
        noc_params: NoC_Params,
        clock_period: float | None = None,
    ):
        # Period in seconds of the clock of the network. It converts the
        # latency of the C2C links, which is in nanoseconds, to cycles
        self._clock_period = clock_period
        self.netifs = []

        # TODO: These should be in a base class.
        # https://github.com/gem5/gem5/issues/3450
        self.ruby_system = ruby_system

        self._num_rows = noc_params.num_rows
        self._num_cols = noc_params.num_cols
        if self._num_rows is None or self._num_cols is None:
            raise ValueError("noc_params must define num_rows and num_cols.")
        if self._num_rows <= 0 or self._num_cols <= 0:
            raise ValueError("num_rows and num_cols must both be > 0.")

        self._num_mesh_routers = self._num_rows * self._num_cols
        self._router_int_latency = noc_params.router_int_latency
        self._router_ext_latency = noc_params.router_ext_latency
        self._router_link_latency = noc_params.router_link_latency
        self._node_link_latency = noc_params.node_link_latency
        self._custom_links = {}
        for src_dst, link_params in noc_params.custom_links.items():
            src, dst = src_dst
            weight, latency = link_params
            self._custom_links[(int(src), int(dst))] = (weight, latency)
            if (dst, src) not in noc_params.custom_links:
                self._custom_links[(int(dst), int(src))] = (weight, latency)
        self._noc_params = noc_params
        self._c2c_links = {}
        self._pairing = noc_params.pairing

        # Keep aligned with CustomMesh in configs/topologies for non-garnet use.
        self._node_router_latency = 0

        self._link_count = 0
        self._int_links = []
        self._ext_links = []

    def _default_c2c_links(self, node_groups):
        """
        The default C2C links of a topology of two NUMA nodes: the two pairs
        in the middle of the neighbor routers that belong to different NUMA
        nodes (all of them if there are two or fewer), ordered by router id.
        The NUMA node of a router is the one of the nodes placed on it.
        Returns {} if there is no such pair.
        """
        router_numa = {}
        for nodes, params in node_groups:
            if params is None or params.numa_nodes is None:
                continue
            routers = params.router_list
            per_router = params.num_nodes_per_router
            for idx in range(len(nodes)):
                router = int(
                    routers[
                        idx // per_router if per_router else idx % len(routers)
                    ]
                )
                numa = params.numa_nodes[idx]
                if router_numa.setdefault(router, numa) != numa:
                    return {}
        if len(set(router_numa.values())) != 2:
            return {}
        cols = self._num_cols
        boundary = []
        for router in sorted(router_numa):
            col = router % cols
            for neighbor in (
                router + 1 if col + 1 < cols else None,
                router + cols,
            ):
                if (
                    neighbor in router_numa
                    and router_numa[neighbor] != router_numa[router]
                    and (router, neighbor) not in self._custom_links
                    and (neighbor, router) not in self._custom_links
                ):
                    boundary.append((router, neighbor))
        if len(boundary) > 2:
            middle = len(boundary) // 2
            boundary = boundary[middle - 1 : middle + 1]
        return {pair: None for pair in boundary}

    def _network_clock_period(self, src, dst):
        if self._clock_period is None:
            raise ValueError(
                "The clock of the network is needed to configure the C2C "
                f"link ({src}, {dst})."
            )
        return self._clock_period

    def _c2c_latency_cycles(self, src, dst, c2c):
        """Latency of a C2C link in cycles of the clock of the link."""
        period = self._c2c_link_clock_period(src, dst, c2c)
        exact = c2c.latency_ns * 1e-9 / period
        cycles = max(1, round(exact))
        if abs(cycles - exact) > 0.01 * exact:
            warn(
                f"C2C link ({src}, {dst}): {c2c.latency_ns} ns is "
                f"{exact:.2f} cycles of the link clock, rounded to {cycles}."
            )
        return cycles

    def _setup_c2c_links(self, node_groups):
        noc_params = self._noc_params
        requested = noc_params.c2c_links
        if requested is None:
            requested = self._default_c2c_links(node_groups)
        resolved = {
            (int(src), int(dst)): (
                noc_params.c2c_default if c2c is None else c2c
            )
            for (src, dst), c2c in requested.items()
        }
        for (src, dst), c2c in resolved.items():
            latency = self._c2c_latency_cycles(src, dst, c2c)
            if c2c.width <= 0:
                raise ValueError(
                    f"C2C link ({src}, {dst}) needs a positive width."
                )
            for pair in ((src, dst), (dst, src)):
                if pair in noc_params.custom_links:
                    raise ValueError(
                        f"Routers {pair} are both in custom_links and "
                        "c2c_links."
                    )
            self._c2c_links[(src, dst)] = c2c
            if (dst, src) not in resolved:
                self._c2c_links[(dst, src)] = c2c
            # A C2C link is created like a custom link
            self._custom_links[(src, dst)] = (c2c.weight, latency)
            if (dst, src) not in resolved:
                self._custom_links[(dst, src)] = (c2c.weight, latency)

    def _check_router_id(self, router_id: int, node_type: CHI_NodeType):
        if router_id < 0 or router_id >= self._num_mesh_routers:
            raise ValueError(
                f"Invalid router index {router_id} for {node_type.name}. "
                f"Valid range is [0, {self._num_mesh_routers - 1}]."
            )

    def _connect_routers(
        self,
        latency: int,
        weight: int,
        src_node: int,
        dst_node: int,
        src_port: str | None,
        dst_port: str | None,
    ):
        self._add_int_links(
            latency,
            weight,
            self._routers[src_node],
            self._routers[dst_node],
            src_port,
            dst_port,
            self._c2c_links.get((src_node, dst_node)),
        )

    _OPPOSITE_PORT = {
        "West": "East",
        "East": "West",
        "South": "North",
        "North": "South",
    }

    def _connect_xy_routers(
        self, weight: int, src_node: int, dst_node: int, dst_port: str
    ):
        latency = self._router_link_latency
        if (src_node, dst_node) in self._custom_links:
            custom_weight, latency = self._custom_links[(src_node, dst_node)]
            if custom_weight is not None and custom_weight != weight:
                fatal(
                    "XY custom link weight (src=%d, dst=%d, weight=%d) "
                    "must be either 'None' or same as XY weight (=%d)",
                    src_node,
                    dst_node,
                    custom_weight,
                    weight,
                )
            assert (src_node, dst_node) in self._custom_non_xy_links
            del self._custom_non_xy_links[(src_node, dst_node)]

        self._connect_routers(
            latency,
            weight,
            src_node,
            dst_node,
            self._OPPOSITE_PORT[dst_port],
            dst_port,
        )

    def _make_xy_mesh(self):
        # East->West, West->East, North->South, South->North
        # XY routing weights
        link_weights = [1, 1, 2, 2]

        # Non-XY custom links will be created later.
        self._custom_non_xy_links = self._custom_links.copy()

        # East output to West input links
        # West output to East input links
        for row in range(self._num_rows):
            for col in range(self._num_cols):
                if col + 1 < self._num_cols:
                    east = col + (row * self._num_cols)
                    west = (col + 1) + (row * self._num_cols)
                    self._connect_xy_routers(
                        link_weights[0], east, west, "West"
                    )
                    self._connect_xy_routers(
                        link_weights[1], west, east, "East"
                    )

        # North output to South input links
        # South output to North input links
        for col in range(self._num_cols):
            for row in range(self._num_rows):
                if row + 1 < self._num_rows:
                    north = col + (row * self._num_cols)
                    south = col + ((row + 1) * self._num_cols)
                    self._connect_xy_routers(
                        link_weights[2], north, south, "South"
                    )
                    self._connect_xy_routers(
                        link_weights[3], south, north, "North"
                    )

    def _make_custom_mesh(self):
        for (src, dst), link_params in self._custom_non_xy_links.items():
            weight, latency = link_params
            if weight is None:
                fatal(
                    "Non XY custom link weight (src=%d, dst=%d) "
                    "not specified",
                    src,
                    dst,
                )
            self._connect_routers(latency, weight, src, dst, None, None)

    def _create_rnf_router(self, mesh_router):
        # Create a zero-latency router bridging RNF controllers and mesh router.
        node_router = self._make_node_router(len(self._routers))
        node_router._row = mesh_router._row
        node_router._col = mesh_router._col
        node_router._main = False
        self._routers.append(node_router)

        for src, dst in (
            (node_router, mesh_router),
            (mesh_router, node_router),
        ):
            self._int_links.append(
                self._make_simple_int_link(
                    link_id=self._link_count,
                    src_node=src,
                    dst_node=dst,
                    latency=self._router_link_latency,
                )
            )
            self._link_count += 1

        return node_router

    def _iter_node_controllers(self, node):
        ctrls = node.getNetworkSideControllers()
        return ctrls if isinstance(ctrls, (list, tuple)) else [ctrls]

    def distribute_nodes(
        self, node_params: Node_Params, node_list: Sequence[Any]
    ):
        if len(node_list) == 0:
            return
        if node_params is None:
            raise ValueError(
                "Node_Params must be provided for non-empty nodes."
            )
        if len(node_params.router_list) == 0:
            raise ValueError(
                f"router_list must not be empty for {node_params.node_type.name}."
            )

        num_nodes_per_router = node_params.num_nodes_per_router
        router_idx_list = node_params.router_list
        # We set the external link latency to the global node_link_larency, unless
        # the latency is specialized by defining a CHI node specific
        # inbound_link_latency
        ext_link_latency = (
            node_params.inbound_link_latency
            if node_params.inbound_link_latency
            else self._node_link_latency
        )

        for router_id in router_idx_list:
            self._check_router_id(int(router_id), node_params.node_type)

        if num_nodes_per_router < 0:
            raise ValueError("num_nodes_per_router must be >= 0.")

        if num_nodes_per_router:
            # Evenly distribute nodes to all listed routers.
            expected_nodes = len(router_idx_list) * num_nodes_per_router

            if expected_nodes < len(node_list):
                fatal(
                    f"{node_params.node_type.name}: Too many nodes for mesh. Expected "
                    f"{expected_nodes}, got {len(node_list)}"
                )
            elif expected_nodes > len(node_list):
                warn(
                    f"{node_params.node_type.name}: Too few nodes for mesh. Expected "
                    f"{expected_nodes}, got {len(node_list)}"
                )

            for idx, node in enumerate(node_list):
                mesh_router_idx = router_idx_list[idx // num_nodes_per_router]
                router = self._routers[mesh_router_idx]

                if node_params.dedicated_router:
                    if node_params.node_type != CHI_NodeType.CHI_RNF:
                        raise ValueError(
                            "Node_Params.dedicated_router is only valid for RNFs."
                        )
                    router = self._create_rnf_router(router)

                for controller in self._iter_node_controllers(node):
                    links = self._make_ext_links(
                        self._link_count,
                        controller,
                        router,
                        ext_link_latency,
                    )
                    self._ext_links.extend(links)
                    self._link_count += len(links)
                    controller._row = router._row
                    controller._col = router._col
        else:
            # Circulate nodes across router_list when num_nodes_per_router == 0.
            idx = 0
            for node in node_list:
                mesh_router_idx = router_idx_list[idx]
                router = self._routers[mesh_router_idx]

                if node_params.dedicated_router:
                    if node_params.node_type != CHI_NodeType.CHI_RNF:
                        raise ValueError(
                            "Node_Params.dedicated_router is only valid for RNFs."
                        )
                    router = self._create_rnf_router(router)

                for controller in self._iter_node_controllers(node):
                    links = self._make_ext_links(
                        self._link_count,
                        controller,
                        router,
                        ext_link_latency,
                    )
                    self._ext_links.extend(links)
                    self._link_count += len(links)
                    controller._row = router._row
                    controller._col = router._col

                idx = (idx + 1) % len(router_idx_list)

    def _auto_pair_hnf_and_snf(self, cache_nodes, mem_nodes, pairing):
        # Use the pairing defined by the configuration to reassign
        # memory ranges.
        pair_debug = False

        print("Pairing HNFs to SNFs")
        print(pairing)

        all_cache = []
        for cache_node in cache_nodes:
            all_cache.extend(cache_node.getNetworkSideControllers())
        all_mem = []
        for mem_node in mem_nodes:
            all_mem.extend(mem_node.getNetworkSideControllers())

        # checks and maps index from pairing map to component
        assert len(pairing) == len(all_cache)

        def _to_list(val):
            return val if isinstance(val, list) else [val]

        for mem in all_mem:
            mem._pairing = []

        pairing_check = max(1, len(all_mem) / len(all_cache))
        for cache_idx, cache in enumerate(all_cache):
            cache._pairing = []
            for mem_idx in _to_list(pairing[cache_idx]):
                cache._pairing.append(all_mem[mem_idx])
                if cache not in all_mem[mem_idx]._pairing:
                    all_mem[mem_idx]._pairing.append(cache)
            assert len(cache._pairing) == pairing_check
            if pair_debug:
                print(cache.path())
                for addr_range in cache.addr_ranges:
                    print(f"{addr_range}")
                for paired in cache._pairing:
                    print("\t" + paired.path())
                    for addr_range in paired.addr_ranges:
                        print(f"\t{addr_range}")

        # all must be paired
        for cache in all_cache:
            assert len(cache._pairing) > 0
        for mem in all_mem:
            assert len(mem._pairing) > 0

        # only support a single range for the main memory controllers
        tgt_range_start = all_mem[0].addr_ranges[0].start.value
        for mem in all_mem:
            for addr_range in mem.addr_ranges:
                if addr_range.start.value != tgt_range_start:
                    fatal(
                        "topologies.CustomMesh: not supporting pairing of "
                        "main memory with multiple ranges"
                    )

        # reassign ranges for a 1 -> N pairing
        def _rerange(src_cntrls, tgt_cntrls, fix_tgt_peer):
            assert len(tgt_cntrls) >= len(src_cntrls)

            def _range_to_bit(addr_ranges):
                bit = None
                for addr_range in addr_ranges:
                    if bit is None:
                        bit = addr_range.intlvMatch
                    else:
                        assert bit == addr_range.intlvMatch
                return bit

            def _get_peer(cntrl):
                return cntrl.memory_out_port.peer.simobj

            sorted_src = list(src_cntrls)
            sorted_src.sort(key=lambda x: _range_to_bit(x.addr_ranges))

            # Paired controllers need sequential interleaving match values.
            intlv_match = 0
            for src in sorted_src:
                for tgt in src._pairing:
                    for addr_range in tgt.addr_ranges:
                        addr_range.intlvMatch = intlv_match
                    if fix_tgt_peer:
                        _get_peer(tgt).range.intlvMatch = intlv_match
                    intlv_match = intlv_match + 1

            # Recreate masks.
            for src in sorted_src:
                for src_range in src.addr_ranges:
                    if src_range.start.value != tgt_range_start:
                        continue
                    new_src_mask = []
                    for mask in src_range.masks:
                        # TODO should mask all the way to the max range size
                        new_src_mask.append(
                            mask
                            | (mask * 2)
                            | (mask * 4)
                            | (mask * 8)
                            | (mask * 16)
                        )
                    for tgt in src._pairing:
                        paired = False
                        for tgt_range in tgt.addr_ranges:
                            if tgt_range.start.value == src_range.start.value:
                                src_range.masks = new_src_mask
                                new_tgt_mask = []
                                lsbs = len(tgt_range.masks) - len(new_src_mask)
                                for idx in range(lsbs):
                                    new_tgt_mask.append(tgt_range.masks[idx])
                                for mask in new_src_mask:
                                    new_tgt_mask.append(mask)
                                tgt_range.masks = new_tgt_mask
                                if fix_tgt_peer:
                                    _get_peer(tgt).range.masks = new_tgt_mask
                                paired = True
                        if not paired:
                            fatal(
                                "topologies.CustomMesh: could not reassign "
                                f"ranges {src.path()} {tgt.path()}"
                            )

        if len(all_mem) >= len(all_cache):
            _rerange(all_cache, all_mem, True)
        else:
            _rerange(all_mem, all_cache, False)

        if pair_debug:
            print("")
            for cache in all_cache:
                assert len(cache._pairing) == pairing_check
                print(cache.path())
                for addr_range in cache.addr_ranges:
                    print(f"{addr_range}")
                for paired in cache._pairing:
                    print("\t" + paired.path())
                    for addr_range in paired.addr_ranges:
                        print(f"\t{addr_range}")

    def connectControllers(
        self,
        rnf: tuple[Sequence[Any], Node_Params] | None = None,
        hnf: tuple[Sequence[Any], Node_Params] | None = None,
        snf: tuple[Sequence[Any], Node_Params] | None = None,
        snf_boot: tuple[Sequence[Any], Node_Params] | None = None,
        rni: tuple[Sequence[Any], Node_Params] | None = None,
        lcn: tuple[Sequence[Any], Node_Params] | None = None,
    ):
        self._setup_c2c_links(
            [(g[0], g[1]) for g in (rnf, hnf, snf, snf_boot, rni, lcn) if g]
        )

        # Create all mesh routers.
        self._routers = [
            self._make_router(i) for i in range(self._num_mesh_routers)
        ]

        # Assign helpers later needed by generate_dot.
        for row in range(self._num_rows):
            for col in range(self._num_cols):
                router_id = col + (row * self._num_cols)
                assert self._routers[router_id].router_id.value == router_id
                self._routers[router_id]._row = row
                self._routers[router_id]._col = col
                self._routers[router_id]._main = True

        self._link_count = 0
        self._int_links = []
        self._ext_links = []

        # Create all mesh internal links.
        self._make_xy_mesh()
        self._make_custom_mesh()

        # Place nodes using only provided (nodes, node_params) tuples.
        for node_group in (rnf, hnf, snf, snf_boot, rni, lcn):
            if node_group is None:
                continue
            nodes, nodes_params = node_group
            self.distribute_nodes(nodes_params, nodes)

        if self._pairing is not None:
            hnf_nodes = [] if hnf is None else hnf[0]
            snf_nodes = [] if snf is None else snf[0]
            self._auto_pair_hnf_and_snf(hnf_nodes, snf_nodes, self._pairing)

        self.routers = self._routers
        self.int_links = self._int_links
        self.ext_links = self._ext_links
        self._finalize_network()

        generate_dot(self, self._num_rows, self._num_cols)


class CustomMesh(SimpleNetwork, _CustomMeshBuilder):
    """Custom mesh topology for CHI stdlib cache hierarchies."""

    def __init__(
        self,
        ruby_system,
        noc_params: NoC_Params,
        clock_period: float | None = None,
    ):
        super().__init__()
        self._init_mesh(ruby_system, noc_params, clock_period)

    def _make_router(self, router_id):
        return Switch(
            router_id=router_id,
            int_routing_latency=self._router_int_latency,
            ext_routing_latency=self._router_ext_latency,
        )

    def _make_node_router(self, router_id):
        return Switch(
            router_id=router_id,
            int_routing_latency=self._node_router_latency,
            ext_routing_latency=self._node_router_latency,
        )

    def _make_simple_int_link(self, **kwargs):
        return SimpleIntLink(**kwargs)

    def _make_ext_links(self, link_id, controller, router, latency):
        return [
            SimpleExtLink(
                link_id=link_id,
                ext_node=controller,
                int_node=router,
                latency=latency,
            )
        ]

    def _c2c_link_clock_period(self, src, dst, c2c):
        # The SimpleNetwork has no clock for the links
        return self._network_clock_period(src, dst)

    def _c2c_bytes_per_cycle(self, src, dst, c2c):
        """Bandwidth of a C2C link (width x clock) in bytes per network cycle"""
        exact = (
            c2c.width
            * toFrequency(c2c.clock)
            * self._network_clock_period(src, dst)
        )
        bytes_per_cycle = max(1, round(exact))
        if abs(bytes_per_cycle - exact) > 0.01 * exact:
            warn(
                f"C2C link ({src}, {dst}): {c2c.width} B at {c2c.clock} is "
                f"{exact:.2f} B per network cycle, rounded to "
                f"{bytes_per_cycle}."
            )
        return bytes_per_cycle

    def _add_int_links(
        self, latency, weight, src, dst, src_port, dst_port, c2c
    ):
        # A C2C link has a single channel for all the vnets
        extra = (
            {
                "serialize_vnets": True,
                "bandwidth_factor": self._c2c_bytes_per_cycle(
                    int(src.router_id), int(dst.router_id), c2c
                ),
            }
            if c2c is not None
            else {}
        )
        self._int_links.append(
            SimpleIntLink(
                link_id=self._link_count,
                src_node=src,
                dst_node=dst,
                dst_inport=dst_port,
                latency=latency,
                weight=weight,
                **extra,
            )
        )
        self._link_count += 1

    def _finalize_network(self):
        pass


class GarnetCustomMesh(GarnetNetwork, _CustomMeshBuilder):
    """
    Custom mesh topology on the Garnet network.

    Between two routers there is one link per CHI channel (req, snp, rsp, dat)
    if Garnet_Params.per_vnet_links is set. A chip-to-chip link (c2c_links)
    is a single narrower link for all the channels, with a SerDes unit at
    each end.
    """

    def __init__(
        self,
        ruby_system,
        noc_params: NoC_Params,
        clock_period: float | None = None,
    ):
        super().__init__()
        self._init_mesh(ruby_system, noc_params, clock_period)
        garnet = noc_params.garnet
        self._garnet = garnet
        self._flit_size = (
            garnet.flit_size
            if garnet.flit_size is not None
            else noc_params.cntrl_msg_size + noc_params.data_width
        )
        self.ni_flit_size = self._flit_size
        self.vcs_per_vnet = garnet.vcs_per_vnet
        self.garnet_deadlock_threshold = garnet.deadlock_threshold
        # Table routing: links have vnets, and custom links are possible
        self.routing_algorithm = 0
        self.num_rows = self._num_rows
        self._c2c_int_links = []

    def _make_router(self, router_id):
        return GarnetRouter(
            router_id=router_id, latency=self._router_int_latency
        )

    def _make_node_router(self, router_id):
        raise ValueError(
            "Node_Params.dedicated_router is not supported by the Garnet "
            "network."
        )

    def _make_simple_int_link(self, **kwargs):
        raise ValueError(
            "Node_Params.dedicated_router is not supported by the Garnet "
            "network."
        )

    def _make_ext_links(self, link_id, controller, router, latency):
        # One link for all the vnets, or one link per vnet. The links of a
        # node are connected to its network interface, which sends and receives
        # the flits of a vnet through the link of the vnet.
        garnet = self._garnet
        vnets = (
            range(int(self.number_of_virtual_networks))
            if garnet.per_vnet_links and garnet.per_vnet_node_links
            else [None]
        )
        return [
            GarnetExtLink(
                link_id=link_id + i,
                ext_node=controller,
                int_node=router,
                latency=latency,
                supported_vnets=[] if vnet is None else [vnet],
            )
            for i, vnet in enumerate(vnets)
        ]

    def _c2c_link_clock_period(self, src, dst, c2c):
        return 1.0 / toFrequency(c2c.clock)

    def _add_int_links(
        self, latency, weight, src, dst, src_port, dst_port, c2c
    ):
        common = {
            "src_node": src,
            "dst_node": dst,
            "src_outport": src_port or "",
            "dst_inport": dst_port or "",
            "latency": latency,
            "weight": weight,
        }
        if c2c is not None:
            # One link for all the vnets, with the width and the clock of the
            # interface. A SerDes unit at each end converts the flits if the
            # width is not the one of the routers, and a clock domain crossing
            # is needed if the clock is not the one of the network.
            router_ids = (int(src.router_id), int(dst.router_id))
            serdes = c2c.width != self._flit_size
            cdc = (
                abs(
                    self._c2c_link_clock_period(*router_ids, c2c)
                    - self._network_clock_period(*router_ids)
                )
                > 1e-15
            )
            link = GarnetIntLink(
                link_id=self._link_count,
                width=c2c.width,
                src_serdes=serdes,
                dst_serdes=serdes,
                src_cdc=cdc,
                dst_cdc=cdc,
                **common,
            )
            self._link_count += 1
            self._int_links.append(link)
            if serdes or cdc:
                self._c2c_int_links.append((link, c2c))
        else:
            # A link per vnet, or one for all the vnets (supported_vnets=[])
            vnets = (
                range(int(self.number_of_virtual_networks))
                if self._garnet.per_vnet_links
                else [None]
            )
            for vnet in vnets:
                self._int_links.append(
                    GarnetIntLink(
                        link_id=self._link_count,
                        supported_vnets=[] if vnet is None else [vnet],
                        **common,
                    )
                )
                self._link_count += 1

    def _finalize_network(self):
        # The links of the chip-to-chip interfaces run at the clock of the
        # interface, and so do their SerDes and clock crossing units
        flit_size = self._flit_size
        for link, c2c in self._c2c_int_links:
            clock_domain = SrcClockDomain(
                clock=c2c.clock, voltage_domain=VoltageDomain()
            )
            link.network_link.clk_domain = clock_domain
            link.credit_link.clk_domain = clock_domain
            for end, vtype_net, vtype_credit in (
                ("src", "OBJECT_LINK", "LINK_OBJECT"),
                ("dst", "LINK_OBJECT", "OBJECT_LINK"),
            ):
                for suffix, target, vtype in (
                    ("net_bridge", link.network_link, vtype_net),
                    ("cred_bridge", link.credit_link, vtype_credit),
                ):
                    setattr(
                        link,
                        f"{end}_{suffix}",
                        NetworkBridge(
                            link=target,
                            vtype=vtype,
                            width=flit_size,
                            serdes_latency=c2c.serdes_latency,
                            cdc_latency=c2c.cdc_latency,
                            clk_domain=clock_domain,
                        ),
                    )
        # A network interface per node
        self.netifs = [
            GarnetNetworkInterface(id=i) for i in range(len(self._ext_links))
        ]

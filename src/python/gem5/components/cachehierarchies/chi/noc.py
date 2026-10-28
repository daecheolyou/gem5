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


from dataclasses import (
    dataclass,
    field,
)
from typing import (
    Dict,
    Optional,
    Tuple,
)


@dataclass
class C2C_Link_Params:
    """
    A chip-to-chip (C2C/D2D) link between two routers. The link serializes all
    the CHI channels (req, snp, rsp, dat): they share the bandwidth of one
    interface, unlike the links inside a chip, which have separate channels.
    The interface is narrower than the NoC and runs at a higher clock, like a
    SerDes. Its bandwidth is width x clock.

    :param latency_ns: link latency in nanoseconds (wires, PHY and package).
        It does not depend on the clock of the network.
    :param width: data width of the interface in bytes per cycle of its clock.
    :param clock: clock of the interface (e.g., "16GHz").
    :param weight: routing weight. None keeps the weight of the mesh link
        between the routers; it is required if the routers are not neighbors
        in the mesh.
    :param serdes_latency: latency in cycles of the serializer and of the
        deserializer at each end of the link (the logic of the link
        controller). Only used by Garnet.
    :param cdc_latency: latency in cycles of the clock domain crossing at each
        end of the link. Only used by Garnet.

    SimpleNetwork has no flits and no clock for the links: the bandwidth of
    the link is width x clock, converted to bytes per cycle of the network
    clock. Garnet models the interface: the link has this width and clock, and
    a SerDes unit (with a clock domain crossing) at each end converts the flits
    of the NoC.
    """

    latency_ns: float = 10.0
    width: int = 8
    clock: str = "16GHz"
    weight: int | None = None
    serdes_latency: int = 1
    cdc_latency: int = 1


@dataclass
class NoC_Params:
    """
    Default parameters for the interconnect. The value of data_width is
    also used to set the data_channel_size for all CHI controllers.
    (see configs/ruby/CHI.py)
    """

    router_link_latency: int = 1
    node_link_latency: int = 1
    router_int_latency: int = 1
    router_ext_latency: int = 1
    router_buffer_size: int = 4
    cntrl_msg_size: int = 8
    req_int_channels: int = 1
    snp_int_channels: int = 1
    rsp_int_channels: int = 1
    dat_int_channels: int = 1
    req_ext_channels: int = 1
    snp_ext_channels: int = 1
    rsp_ext_channels: int = 1
    dat_ext_channels: int = 1
    data_width: int = 32
    # Map of (src,dst) -> (weight,latency) in cycles.
    # A custom link updates the weight and latency between routers src and
    # dst. The custom latency applies in both directions unless both
    # (src,dst) and (dst,src) are present. A new link is created if no
    # src->dst link exists.
    custom_links: dict[tuple[int, int], tuple[int | None, int]] = field(
        default_factory=dict
    )
    # Map of (src,dst) -> C2C_Link_Params or None. Routers src and dst are
    # connected by a chip-to-chip link: like a custom link, but all the
    # channels share the bandwidth of the link. None uses c2c_default. The
    # parameters apply in both directions unless both (src,dst) and (dst,src)
    # are present. A router pair can not be both a custom link and a C2C link.
    # If it is None (default), a topology of two NUMA nodes gets two C2C links
    # between the NUMA nodes: the two pairs in the middle of the neighbor
    # routers of different NUMA nodes (ordered by router id). Use {} for no
    # C2C link.
    c2c_links: dict[tuple[int, int], C2C_Link_Params | None] | None = None
    # Parameters of the C2C links that do not specify them
    c2c_default: C2C_Link_Params = field(default_factory=C2C_Link_Params)

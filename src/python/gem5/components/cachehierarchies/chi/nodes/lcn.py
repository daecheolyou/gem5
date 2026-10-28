# Copyright (c) 2026 Hyundai Motor Company. All rights reserved.
# Copyright (c) 2021 ARM Limited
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

from m5.objects import (
    CBusy,
    CBusyTracker,
    ClockDomain,
    RubyCache,
    RubyNetwork,
)
from m5.params import (
    NULL,
    AddrRange,
)

from .abstract_node import (
    CacheController,
    CHI_Node,
    CHI_NodeType,
)


class CHI_LCNController(CacheController):
    """Local coherency node (LCN) cache controller.

    In a multi-chip (NUMA) system, accessing memory that belongs to a remote
    NUMA node is much more expensive than accessing local memory. The LCN
    reduces remote traffic. It is the local point of contact for all the
    addresses owned by remote NUMA nodes:

    - It caches remote data, so that requests from the local request nodes
      that hit in the LCN do not leave the NUMA node.
    - It tracks which local request nodes have a copy of remote lines (it
      acts as a snoop filter). When the LCN misses, but another local request
      node has the line, it snoops that node instead of going to the remote
      home node.

    Toward the local request nodes, the LCN behaves like a home node: it is
    the downstream of the RNFs for the remote address ranges. Toward the
    remote home nodes (HNFs), it behaves like a request node, i.e., the LCN
    is not the point of coherency. For this reason it is modeled as a strictly
    inclusive MOESI cache like the L2 (``is_HN`` is False) shared by all
    the request nodes of the NUMA node.
    """

    def __init__(
        self,
        network: RubyNetwork,
        cache_line_size,
        clk_domain: ClockDomain,
        cache: RubyCache,
        addr_ranges: list[AddrRange],
    ):
        super().__init__(network, cache_line_size)

        self.sequencer = NULL
        self.cache = cache
        self.prefetcher = NULL
        self.use_prefetcher = False
        self.addr_ranges = addr_ranges
        self.clk_domain = clk_domain
        self.send_evictions = False
        self.cbusy_generator = CBusy()
        self.cbusy_tracker = CBusyTracker()

        # The LCN is not the point of coherency
        self.is_HN = False
        self.enable_DMT = False
        self.enable_DCT = False

        # Strict inclusive MOESI
        self.allow_SD = True
        self.alloc_on_seq_acc = False
        self.alloc_on_seq_line_write = False
        self.alloc_on_readshared = True
        self.alloc_on_readunique = True
        self.alloc_on_readonce = True
        self.alloc_on_writeback = True
        self.alloc_on_atomic = False
        self.dealloc_on_unique = False
        self.dealloc_on_shared = False
        self.dealloc_backinv_unique = True
        self.dealloc_backinv_shared = True

        # It is shared by all the request nodes in the NUMA node, and it is
        # snooped by the remote home nodes
        self.number_of_TBEs = 32
        self.number_of_repl_TBEs = 32
        self.number_of_snoop_TBEs = 16
        self.number_of_DVM_TBEs = 1  # should not receive any dvm
        self.number_of_DVM_snoop_TBEs = 1  # should not receive any dvm
        self.unify_repl_TBEs = False


class CHI_LCN(CHI_Node):
    """
    Encapsulates a local coherency node (LCN) controller.
    A NUMA node has either a single LCN or one LCN per HNF. In the latter
    case, the LCNs are sliced like the HNFs (a HN-S).
    """

    def __init__(self, ruby_system, cntrl):
        super().__init__(ruby_system, CHI_NodeType.CHI_LCN)
        self.cntrl = cntrl

    def getNetworkSideControllers(self):
        """
        Returns all ruby controllers that need to be connected to the
        network
        """
        return [self.cntrl]

    def getAllControllers(self):
        """
        Returns all ruby controllers associated with this node
        """
        return [self.cntrl]

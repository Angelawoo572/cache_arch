"""M9-only extensions. All original arms retain their original SimObjects."""
from m5.objects.Cache import Cache
from m5.objects.NpSppGuard import NpSignaturePathPrefetcherV2
from m5.objects.Prefetcher import BasePrefetcher, StridePrefetcher
from m5.objects.Probe import ProbeListenerObject
from m5.params import *
from m5.proxy import Parent


class NpM9Cache(Cache):
    type = "NpM9Cache"
    cxx_class = "gem5::NpM9Cache"
    cxx_header = "np_ext/np_m9.hh"


class NpM9Stride(StridePrefetcher):
    type = "NpM9Stride"
    cxx_class = "gem5::prefetch::NpM9Stride"
    cxx_header = "np_ext/np_m9.hh"


class NpM9Spp(NpSignaturePathPrefetcherV2):
    type = "NpM9Spp"
    cxx_class = "gem5::prefetch::NpM9Spp"
    cxx_header = "np_ext/np_m9.hh"


class NpM9Sink(BasePrefetcher):
    """Receive ML packets at the LLC. No training or predictions at this port."""

    type = "NpM9Sink"
    cxx_class = "gem5::prefetch::NpM9Sink"
    cxx_header = "np_ext/np_m9.hh"
    prefetch_on_pf_hit = False
    on_read = False
    on_write = False
    on_inst = False
    on_data = False


class NpM9(ProbeListenerObject):
    type = "NpM9"
    cxx_class = "gem5::NpM9"
    cxx_header = "np_ext/np_m9.hh"
    sys = Param.System(Parent.any, "Single-core SE system")
    l1d = Param.NpM9Cache("L1 data")
    l2 = Param.NpM9Cache("L2")
    l3 = Param.NpM9Cache("Last level")
    out_dir = Param.String("M9 files under m5out")
    start_inst = Param.Counter("Committed warmup")
    measure_insts = Param.Counter("Fixed work")
    trace_stride = Param.Bool(False, "Record native Stride decisions before queue filtering")
    record_events = Param.Bool("Write S7 and S10")
    starts = Param.Unsigned("1 step, 2 line, 4 fill, 8 value return")
    distance = Param.Unsigned("Same-PC instances")
    depth = Param.Unsigned("Maximum links")
    width = Param.Unsigned("Maximum fields or lanes per start")
    budget = Param.Unsigned("Combined handoffs per aligned 16 cycles, 0 uncapped")
    ml_dest = Param.String("L2", "ML issue port: L2, LLC or LEAF")
    neural_config = Param.String("", "Online model descriptor, empty for the table baseline")


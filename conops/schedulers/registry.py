"""Look up scheduler classes by the kinds a configuration names."""

from collections.abc import Mapping
from types import MappingProxyType

from ..config.scheduler import SchedulerKind
from .constrained_first_scheduler import ConstrainedFirstScheduler
from .cpsat_only_scheduler import CpSatOnlyScheduler
from .cpsat_scheduler import CpSatScheduler
from .local_search_scheduler import LocalSearchScheduler
from .mip_only_scheduler import MipOnlyScheduler
from .mip_scheduler import MipScheduler
from .price_based_scheduler import PriceBasedScheduler
from .priority_scheduler import PriorityScheduler
from .skeleton_search_scheduler import SkeletonSearchScheduler
from .time_network_scheduler import TimeNetworkScheduler

SCHEDULERS: Mapping[SchedulerKind, type[PriorityScheduler]] = MappingProxyType(
    {
        SchedulerKind.PRIORITY: PriorityScheduler,
        SchedulerKind.LOCAL_SEARCH: LocalSearchScheduler,
        SchedulerKind.CP_SAT: CpSatScheduler,
        SchedulerKind.CONSTRAINED_FIRST: ConstrainedFirstScheduler,
        SchedulerKind.PRICE_BASED: PriceBasedScheduler,
        SchedulerKind.TIME_NETWORK: TimeNetworkScheduler,
        SchedulerKind.SKELETON_SEARCH: SkeletonSearchScheduler,
        SchedulerKind.MIP: MipScheduler,
        SchedulerKind.MIP_ONLY: MipOnlyScheduler,
        SchedulerKind.CP_SAT_ONLY: CpSatOnlyScheduler,
    }
)
"""Scheduler class for each :class:`~conops.config.SchedulerKind`."""


def scheduler_class(kind: SchedulerKind) -> type[PriorityScheduler]:
    """Return the scheduler class for a configured scheduler kind."""
    return SCHEDULERS[kind]
